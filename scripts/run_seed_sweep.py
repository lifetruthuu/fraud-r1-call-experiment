from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_SPECS: dict[str, dict[str, str]] = {
    "tfidf_baseline": {
        "type": "tfidf",
        "config": "configs/tfidf_baseline.json",
        "output_name": "tfidf_baseline",
    },
    "textcnn_char": {
        "type": "textcnn",
        "config": "configs/textcnn_char.json",
        "output_name": "textcnn_char",
    },
    "macbert_base": {
        "type": "transformer",
        "config": "configs/macbert_base.json",
        "output_name": "macbert_base",
    },
    "macbert_multitask_elcf": {
        "type": "multitask",
        "config": "configs/macbert_multitask_elcf.json",
        "output_name": "macbert_multitask_elcf",
    },
    "textcnn_augmented": {
        "type": "textcnn",
        "config": "configs/textcnn_char_augmented.json",
        "output_name": "textcnn_augmented",
    },
    "macbert_augmented": {
        "type": "transformer",
        "config": "configs/macbert_augmented.json",
        "output_name": "macbert_augmented",
    },
    "macbert_multitask_elcf_augmented": {
        "type": "multitask",
        "config": "configs/macbert_multitask_elcf_augmented.json",
        "output_name": "macbert_multitask_elcf_augmented",
    },
}


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_seed_list(value: str) -> list[int]:
    return [int(item) for item in parse_csv_list(value)]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(name: str, command: list[str], continue_on_error: bool) -> dict[str, Any]:
    print(f"\n===== {name} =====")
    print(" ".join(command))
    started = time.time()
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    row = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "elapsed_seconds": round(time.time() - started, 3),
        "status": "ok" if completed.returncode == 0 else "failed",
    }
    if completed.returncode != 0 and not continue_on_error:
        raise SystemExit(f"Step failed: {name} (return code {completed.returncode})")
    return row


def make_seed_config(model_name: str, seed: int, sweep_dir: Path) -> tuple[Path, Path]:
    spec = MODEL_SPECS[model_name]
    config = load_json(PROJECT_ROOT / spec["config"])
    output_dir = sweep_dir / spec["output_name"] / f"seed_{seed}"
    config["seed"] = seed
    config["output_dir"] = output_dir.as_posix()
    config_path = sweep_dir / "configs" / f"{model_name}_seed_{seed}.json"
    write_json(config_path, config)
    return config_path, output_dir


def add_device(command: list[str], device: str | None) -> list[str]:
    if device:
        return command + ["--device", device]
    return command


def commands_for_model(model_name: str, seed: int, config_path: Path, output_dir: Path, device: str | None, py: str) -> list[tuple[str, list[str]]]:
    spec = MODEL_SPECS[model_name]
    model_type = spec["type"]
    if model_type == "tfidf":
        return [
            (f"{model_name}_seed_{seed}_train", [py, "scripts/train_tfidf_baseline.py", "--config", config_path.as_posix()]),
            (
                f"{model_name}_seed_{seed}_robustness",
                [
                    py,
                    "scripts/evaluate_tfidf_robustness.py",
                    "--config",
                    config_path.as_posix(),
                    "--model",
                    (output_dir / "model.joblib").as_posix(),
                    "--out-dir",
                    (output_dir / "robustness").as_posix(),
                ],
            ),
        ]
    if model_type == "textcnn":
        return [
            (f"{model_name}_seed_{seed}_train", add_device([py, "scripts/train_textcnn.py", "--config", config_path.as_posix()], device)),
            (
                f"{model_name}_seed_{seed}_original",
                add_device(
                    [
                        py,
                        "scripts/evaluate_model.py",
                        "--checkpoint",
                        (output_dir / "model.pt").as_posix(),
                        "--data",
                        "data/experiment/supervised/test_original.csv",
                        "--out-dir",
                        (output_dir / "eval_original").as_posix(),
                    ],
                    device,
                ),
            ),
            (
                f"{model_name}_seed_{seed}_robustness",
                add_device(
                    [
                        py,
                        "scripts/evaluate_robustness.py",
                        "--checkpoint",
                        (output_dir / "model.pt").as_posix(),
                        "--robustness-dir",
                        "data/experiment/robustness",
                        "--out-dir",
                        (output_dir / "robustness").as_posix(),
                    ],
                    device,
                ),
            ),
        ]
    if model_type == "transformer":
        return [
            (f"{model_name}_seed_{seed}_train", add_device([py, "scripts/train_transformer.py", "--config", config_path.as_posix()], device)),
            (
                f"{model_name}_seed_{seed}_original",
                add_device(
                    [
                        py,
                        "scripts/evaluate_transformer.py",
                        "--config",
                        config_path.as_posix(),
                        "--model-dir",
                        (output_dir / "best_model").as_posix(),
                        "--data",
                        "data/experiment/supervised/test_original.csv",
                        "--out-dir",
                        (output_dir / "eval_original").as_posix(),
                    ],
                    device,
                ),
            ),
            (
                f"{model_name}_seed_{seed}_robustness",
                add_device(
                    [
                        py,
                        "scripts/evaluate_transformer_robustness.py",
                        "--config",
                        config_path.as_posix(),
                        "--model-dir",
                        (output_dir / "best_model").as_posix(),
                        "--robustness-dir",
                        "data/experiment/robustness",
                        "--out-dir",
                        (output_dir / "robustness").as_posix(),
                    ],
                    device,
                ),
            ),
        ]
    if model_type == "multitask":
        return [
            (f"{model_name}_seed_{seed}_train", add_device([py, "scripts/train_multitask_transformer.py", "--config", config_path.as_posix()], device)),
            (
                f"{model_name}_seed_{seed}_original",
                add_device(
                    [
                        py,
                        "scripts/evaluate_multitask_transformer.py",
                        "--model-dir",
                        (output_dir / "best_model").as_posix(),
                        "--data",
                        "data/experiment/supervised/test_original.csv",
                        "--out-dir",
                        (output_dir / "eval_original").as_posix(),
                    ],
                    device,
                ),
            ),
            (
                f"{model_name}_seed_{seed}_robustness",
                add_device(
                    [
                        py,
                        "scripts/evaluate_multitask_transformer_robustness.py",
                        "--model-dir",
                        (output_dir / "best_model").as_posix(),
                        "--robustness-dir",
                        "data/experiment/robustness",
                        "--out-dir",
                        (output_dir / "robustness").as_posix(),
                    ],
                    device,
                ),
            ),
        ]
    raise ValueError(f"Unsupported model type: {model_type}")


def read_original_metrics(sweep_dir: Path, model_name: str, seed: int) -> dict[str, Any] | None:
    output_dir = sweep_dir / MODEL_SPECS[model_name]["output_name"] / f"seed_{seed}"
    if MODEL_SPECS[model_name]["type"] == "tfidf":
        path = output_dir / "metrics.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        if "split" in df.columns:
            df = df[df["split"] == "test_original"]
    else:
        path = output_dir / "eval_original" / "metrics.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    row["model_name"] = model_name
    row["seed"] = seed
    row["source_file"] = path.as_posix()
    return row


def read_robustness_metrics(sweep_dir: Path, model_name: str, seed: int) -> pd.DataFrame:
    output_dir = sweep_dir / MODEL_SPECS[model_name]["output_name"] / f"seed_{seed}"
    path = output_dir / "robustness" / "robustness_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["model_name"] = model_name
    df["seed"] = seed
    df["source_file"] = path.as_posix()
    return df


def aggregate_numeric(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    numeric_cols = [
        col
        for col in df.columns
        if col not in set(group_cols + ["source_file", "seed"]) and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not numeric_cols:
        return pd.DataFrame()
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = int(group["seed"].nunique()) if "seed" in group.columns else int(len(group))
        for col in numeric_cols:
            row[f"{col}_mean"] = round(float(group[col].mean()), 6)
            row[f"{col}_std"] = round(float(group[col].std(ddof=0)), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_results(sweep_dir: Path, models: list[str], seeds: list[int]) -> dict[str, str]:
    summary_dir = sweep_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    original_rows = []
    robustness_frames = []
    for model_name in models:
        for seed in seeds:
            row = read_original_metrics(sweep_dir, model_name, seed)
            if row is not None:
                original_rows.append(row)
            robustness = read_robustness_metrics(sweep_dir, model_name, seed)
            if not robustness.empty:
                robustness_frames.append(robustness)

    outputs: dict[str, str] = {}
    original = pd.DataFrame(original_rows)
    if not original.empty:
        original_path = summary_dir / "original_by_seed.csv"
        original.to_csv(original_path, index=False)
        outputs["original_by_seed"] = original_path.as_posix()
        original_agg = aggregate_numeric(original, ["model_name"])
        original_agg_path = summary_dir / "original_mean_std.csv"
        original_agg.to_csv(original_agg_path, index=False)
        outputs["original_mean_std"] = original_agg_path.as_posix()

    robustness = pd.concat(robustness_frames, ignore_index=True) if robustness_frames else pd.DataFrame()
    if not robustness.empty:
        robustness_path = summary_dir / "robustness_by_seed.csv"
        robustness.to_csv(robustness_path, index=False)
        outputs["robustness_by_seed"] = robustness_path.as_posix()
        robustness_agg = aggregate_numeric(robustness, ["model_name", "strategy"])
        robustness_agg_path = summary_dir / "robustness_mean_std.csv"
        robustness_agg.to_csv(robustness_agg_path, index=False)
        outputs["robustness_mean_std"] = robustness_agg_path.as_posix()

    manifest_path = summary_dir / "seed_sweep_summary.json"
    write_json(manifest_path, {"models": models, "seeds": seeds, "outputs": outputs})
    outputs["manifest"] = manifest_path.as_posix()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or aggregate multi-seed fraud-call experiments.")
    parser.add_argument("--models", default="tfidf_baseline,textcnn_char,macbert_base")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--out-dir", default="outputs/seed_sweep")
    parser.add_argument("--device")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    models = parse_csv_list(args.models)
    seeds = parse_seed_list(args.seeds)
    unknown = sorted(set(models) - set(MODEL_SPECS))
    if unknown:
        raise SystemExit(f"Unknown models: {unknown}. Available: {sorted(MODEL_SPECS)}")

    sweep_dir = PROJECT_ROOT / args.out_dir
    py = sys.executable
    results: list[dict[str, Any]] = []
    if not args.aggregate_only:
        for model_name in models:
            for seed in seeds:
                config_path, output_dir = make_seed_config(model_name, seed, sweep_dir)
                for step_name, command in commands_for_model(model_name, seed, config_path, output_dir, args.device, py):
                    results.append(run_step(step_name, command, args.continue_on_error))

    outputs = aggregate_results(sweep_dir, models, seeds)
    manifest = {
        "project_root": PROJECT_ROOT.as_posix(),
        "models": models,
        "seeds": seeds,
        "aggregate_only": args.aggregate_only,
        "steps": results,
        "outputs": outputs,
    }
    manifest_path = sweep_dir / "seed_sweep_manifest.json"
    write_json(manifest_path, manifest)
    print(f"Saved seed sweep manifest to {manifest_path}")
    if outputs:
        print(json.dumps(outputs, ensure_ascii=False, indent=2))

    failed = [row for row in results if row["returncode"] != 0]
    if failed:
        raise SystemExit(f"{len(failed)} seed-sweep step(s) failed. See {manifest_path}")


if __name__ == "__main__":
    main()
