from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(name: str, command: list[str], continue_on_error: bool) -> dict[str, Any]:
    print(f"\n===== {name} =====")
    print(" ".join(command))
    started = time.time()
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    elapsed = round(time.time() - started, 3)
    row = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "status": "ok" if completed.returncode == 0 else "failed",
    }
    if completed.returncode != 0 and not continue_on_error:
        raise SystemExit(f"Step failed: {name} (return code {completed.returncode})")
    return row


def add_device(command: list[str], device: str | None) -> list[str]:
    if device:
        return command + ["--device", device]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full fraud-call experiment pipeline on a server.")
    parser.add_argument("--skip-data", action="store_true", help="Do not regenerate datasets.")
    parser.add_argument("--skip-env", action="store_true", help="Do not run environment checks.")
    parser.add_argument("--strict-env", action="store_true", help="Fail early if dependencies/files are missing.")
    parser.add_argument("--skip-tfidf", action="store_true")
    parser.add_argument("--skip-textcnn", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--include-multitask", action="store_true", help="Also run the ELCF-inspired multi-task MacBERT experiment.")
    parser.add_argument("--include-enhanced-training", action="store_true", help="Also train/evaluate models on Fraud-R1-Call augmented training data.")
    parser.add_argument("--include-seed-sweep", action="store_true", help="Also run multi-seed experiments for selected models.")
    parser.add_argument("--seed-sweep-models", default="tfidf_baseline,textcnn_char,macbert_base")
    parser.add_argument("--seed-sweep-seeds", default="42,43,44")
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument("--skip-error-analysis", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--device", help="Forward device value, e.g. cuda, cpu, mps, or auto.")
    parser.add_argument("--transformer-config", default="configs/macbert_base.json")
    parser.add_argument("--augmented-transformer-config", default="configs/macbert_augmented.json")
    parser.add_argument("--multitask-config", default="configs/macbert_multitask_elcf.json")
    parser.add_argument("--augmented-multitask-config", default="configs/macbert_multitask_elcf_augmented.json")
    parser.add_argument("--textcnn-config", default="configs/textcnn_char.json")
    parser.add_argument("--augmented-textcnn-config", default="configs/textcnn_char_augmented.json")
    parser.add_argument("--tfidf-config", default="configs/tfidf_baseline.json")
    parser.add_argument("--transformer-epochs", type=int)
    parser.add_argument("--augmented-transformer-epochs", type=int)
    parser.add_argument("--multitask-epochs", type=int)
    parser.add_argument("--augmented-multitask-epochs", type=int)
    parser.add_argument("--textcnn-epochs", type=int)
    parser.add_argument("--augmented-textcnn-epochs", type=int)
    parser.add_argument("--transformer-batch-size", type=int)
    parser.add_argument("--augmented-transformer-batch-size", type=int)
    parser.add_argument("--multitask-batch-size", type=int)
    parser.add_argument("--augmented-multitask-batch-size", type=int)
    parser.add_argument("--textcnn-batch-size", type=int)
    parser.add_argument("--augmented-textcnn-batch-size", type=int)
    parser.add_argument("--manifest-out", default="outputs/run_suite/run_manifest.json")
    args = parser.parse_args()

    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    if not args.skip_env:
        command = [py, "scripts/check_environment.py"]
        if args.strict_env:
            command.append("--strict")
        steps.append(("environment_check", command))

    if not args.skip_data:
        steps.extend(
            [
                ("prepare_dataset", [py, "scripts/prepare_dataset.py"]),
                ("generate_robustness_sets", [py, "scripts/generate_robustness_sets.py"]),
                ("build_model_datasets", [py, "scripts/build_model_datasets.py"]),
                ("build_augmented_training_data", [py, "scripts/build_augmented_training_data.py"]),
                ("inspect_datasets", [py, "scripts/inspect_datasets.py"]),
            ]
        )

    if not args.skip_tfidf:
        steps.extend(
            [
                ("train_tfidf_baseline", [py, "scripts/train_tfidf_baseline.py", "--config", args.tfidf_config]),
                ("evaluate_tfidf_robustness", [py, "scripts/evaluate_tfidf_robustness.py", "--config", args.tfidf_config]),
            ]
        )

    if not args.skip_textcnn:
        train_cmd = [py, "scripts/train_textcnn.py", "--config", args.textcnn_config]
        if args.textcnn_epochs is not None:
            train_cmd.extend(["--epochs", str(args.textcnn_epochs)])
        if args.textcnn_batch_size is not None:
            train_cmd.extend(["--batch-size", str(args.textcnn_batch_size)])
        train_cmd = add_device(train_cmd, args.device)
        steps.append(("train_textcnn", train_cmd))
        steps.append(
            (
                "evaluate_textcnn_original",
                add_device(
                    [
                        py,
                        "scripts/evaluate_model.py",
                        "--checkpoint",
                        "outputs/textcnn_char/model.pt",
                        "--data",
                        "data/experiment/supervised/test_original.csv",
                        "--out-dir",
                        "outputs/textcnn_char/eval_original",
                    ],
                    args.device,
                ),
            )
        )
        steps.append(
            (
                "evaluate_textcnn_robustness",
                add_device(
                    [
                        py,
                        "scripts/evaluate_robustness.py",
                        "--checkpoint",
                        "outputs/textcnn_char/model.pt",
                        "--robustness-dir",
                        "data/experiment/robustness",
                        "--out-dir",
                        "outputs/textcnn_char/robustness",
                    ],
                    args.device,
                ),
            )
        )

    if not args.skip_transformer:
        train_cmd = [py, "scripts/train_transformer.py", "--config", args.transformer_config]
        if args.transformer_epochs is not None:
            train_cmd.extend(["--epochs", str(args.transformer_epochs)])
        if args.transformer_batch_size is not None:
            train_cmd.extend(["--batch-size", str(args.transformer_batch_size)])
        train_cmd = add_device(train_cmd, args.device)
        steps.append(("train_transformer", train_cmd))
        steps.append(
            (
                "evaluate_transformer_original",
                add_device(
                    [
                        py,
                        "scripts/evaluate_transformer.py",
                        "--config",
                        args.transformer_config,
                        "--model-dir",
                        "outputs/macbert_base/best_model",
                        "--data",
                        "data/experiment/supervised/test_original.csv",
                        "--out-dir",
                        "outputs/macbert_base/eval_original",
                    ],
                    args.device,
                ),
            )
        )
        steps.append(
            (
                "evaluate_transformer_robustness",
                add_device(
                    [
                        py,
                        "scripts/evaluate_transformer_robustness.py",
                        "--config",
                        args.transformer_config,
                        "--model-dir",
                        "outputs/macbert_base/best_model",
                        "--robustness-dir",
                        "data/experiment/robustness",
                        "--out-dir",
                        "outputs/macbert_base/robustness",
                    ],
                    args.device,
                ),
            )
        )

    if args.include_multitask:
        train_cmd = [py, "scripts/train_multitask_transformer.py", "--config", args.multitask_config]
        if args.multitask_epochs is not None:
            train_cmd.extend(["--epochs", str(args.multitask_epochs)])
        if args.multitask_batch_size is not None:
            train_cmd.extend(["--batch-size", str(args.multitask_batch_size)])
        train_cmd = add_device(train_cmd, args.device)
        steps.append(("train_multitask_transformer", train_cmd))
        steps.append(
            (
                "evaluate_multitask_transformer_original",
                add_device(
                    [
                        py,
                        "scripts/evaluate_multitask_transformer.py",
                        "--model-dir",
                        "outputs/macbert_multitask_elcf/best_model",
                        "--data",
                        "data/experiment/supervised/test_original.csv",
                        "--out-dir",
                        "outputs/macbert_multitask_elcf/eval_original",
                    ],
                    args.device,
                ),
            )
        )
        steps.append(
            (
                "evaluate_multitask_transformer_robustness",
                add_device(
                    [
                        py,
                        "scripts/evaluate_multitask_transformer_robustness.py",
                        "--model-dir",
                        "outputs/macbert_multitask_elcf/best_model",
                        "--robustness-dir",
                        "data/experiment/robustness",
                        "--out-dir",
                        "outputs/macbert_multitask_elcf/robustness",
                    ],
                    args.device,
                ),
            )
        )

    if args.include_enhanced_training:
        if not args.skip_textcnn:
            train_cmd = [py, "scripts/train_textcnn.py", "--config", args.augmented_textcnn_config]
            if args.augmented_textcnn_epochs is not None:
                train_cmd.extend(["--epochs", str(args.augmented_textcnn_epochs)])
            if args.augmented_textcnn_batch_size is not None:
                train_cmd.extend(["--batch-size", str(args.augmented_textcnn_batch_size)])
            train_cmd = add_device(train_cmd, args.device)
            steps.append(("train_textcnn_augmented", train_cmd))
            steps.append(
                (
                    "evaluate_textcnn_augmented_original",
                    add_device(
                        [
                            py,
                            "scripts/evaluate_model.py",
                            "--checkpoint",
                            "outputs/textcnn_augmented/model.pt",
                            "--data",
                            "data/experiment/supervised/test_original.csv",
                            "--out-dir",
                            "outputs/textcnn_augmented/eval_original",
                        ],
                        args.device,
                    ),
                )
            )
            steps.append(
                (
                    "evaluate_textcnn_augmented_robustness",
                    add_device(
                        [
                            py,
                            "scripts/evaluate_robustness.py",
                            "--checkpoint",
                            "outputs/textcnn_augmented/model.pt",
                            "--robustness-dir",
                            "data/experiment/robustness",
                            "--out-dir",
                            "outputs/textcnn_augmented/robustness",
                        ],
                        args.device,
                    ),
                )
            )
        if not args.skip_transformer:
            train_cmd = [py, "scripts/train_transformer.py", "--config", args.augmented_transformer_config]
            if args.augmented_transformer_epochs is not None:
                train_cmd.extend(["--epochs", str(args.augmented_transformer_epochs)])
            if args.augmented_transformer_batch_size is not None:
                train_cmd.extend(["--batch-size", str(args.augmented_transformer_batch_size)])
            train_cmd = add_device(train_cmd, args.device)
            steps.append(("train_transformer_augmented", train_cmd))
            steps.append(
                (
                    "evaluate_transformer_augmented_original",
                    add_device(
                        [
                            py,
                            "scripts/evaluate_transformer.py",
                            "--config",
                            args.augmented_transformer_config,
                            "--model-dir",
                            "outputs/macbert_augmented/best_model",
                            "--data",
                            "data/experiment/supervised/test_original.csv",
                            "--out-dir",
                            "outputs/macbert_augmented/eval_original",
                        ],
                        args.device,
                    ),
                )
            )
            steps.append(
                (
                    "evaluate_transformer_augmented_robustness",
                    add_device(
                        [
                            py,
                            "scripts/evaluate_transformer_robustness.py",
                            "--config",
                            args.augmented_transformer_config,
                            "--model-dir",
                            "outputs/macbert_augmented/best_model",
                            "--robustness-dir",
                            "data/experiment/robustness",
                            "--out-dir",
                            "outputs/macbert_augmented/robustness",
                        ],
                        args.device,
                    ),
                )
            )
        if args.include_multitask:
            train_cmd = [py, "scripts/train_multitask_transformer.py", "--config", args.augmented_multitask_config]
            if args.augmented_multitask_epochs is not None:
                train_cmd.extend(["--epochs", str(args.augmented_multitask_epochs)])
            if args.augmented_multitask_batch_size is not None:
                train_cmd.extend(["--batch-size", str(args.augmented_multitask_batch_size)])
            train_cmd = add_device(train_cmd, args.device)
            steps.append(("train_multitask_transformer_augmented", train_cmd))
            steps.append(
                (
                    "evaluate_multitask_transformer_augmented_original",
                    add_device(
                        [
                            py,
                            "scripts/evaluate_multitask_transformer.py",
                            "--model-dir",
                            "outputs/macbert_multitask_elcf_augmented/best_model",
                            "--data",
                            "data/experiment/supervised/test_original.csv",
                            "--out-dir",
                            "outputs/macbert_multitask_elcf_augmented/eval_original",
                        ],
                        args.device,
                    ),
                )
            )
            steps.append(
                (
                    "evaluate_multitask_transformer_augmented_robustness",
                    add_device(
                        [
                            py,
                            "scripts/evaluate_multitask_transformer_robustness.py",
                            "--model-dir",
                            "outputs/macbert_multitask_elcf_augmented/best_model",
                            "--robustness-dir",
                            "data/experiment/robustness",
                            "--out-dir",
                            "outputs/macbert_multitask_elcf_augmented/robustness",
                        ],
                        args.device,
                    ),
                )
            )

    if args.include_seed_sweep:
        steps.append(
            (
                "run_seed_sweep",
                add_device(
                    [
                        py,
                        "scripts/run_seed_sweep.py",
                        "--models",
                        args.seed_sweep_models,
                        "--seeds",
                        args.seed_sweep_seeds,
                    ],
                    args.device,
                ),
            )
        )

    if not args.skip_summary:
        steps.append(("summarize_results", [py, "scripts/summarize_results.py"]))
    if not args.skip_error_analysis:
        steps.append(("analyze_errors", [py, "scripts/analyze_errors.py"]))
    if not args.skip_report:
        steps.append(("generate_experiment_report", [py, "scripts/generate_experiment_report.py"]))
    if not args.skip_validation:
        validate_cmd = [py, "scripts/validate_experiment_outputs.py"]
        if not args.skip_tfidf and not args.skip_textcnn and not args.skip_transformer:
            validate_cmd.append("--strict")
        if args.include_multitask:
            validate_cmd.append("--include-multitask")
        if args.include_enhanced_training:
            validate_cmd.append("--include-enhanced")
        if args.include_seed_sweep:
            validate_cmd.append("--include-seed-sweep")
        steps.append(("validate_experiment_outputs", validate_cmd))

    results = []
    suite_started = time.time()
    for name, command in steps:
        results.append(run_step(name, command, args.continue_on_error))

    manifest = {
        "project_root": PROJECT_ROOT.as_posix(),
        "python": py,
        "elapsed_seconds": round(time.time() - suite_started, 3),
        "args": vars(args),
        "steps": results,
    }
    out_path = PROJECT_ROOT / args.manifest_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved run manifest to {out_path}")

    failed = [row for row in results if row["returncode"] != 0]
    if failed:
        raise SystemExit(f"{len(failed)} step(s) failed. See {out_path}")


if __name__ == "__main__":
    main()
