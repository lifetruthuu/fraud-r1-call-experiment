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


def add_device(command: list[str], device: str | None) -> list[str]:
    if device:
        return command + ["--device", device]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tiny server smoke test on balanced data subsets.")
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--include-transformer", action="store_true")
    parser.add_argument("--include-multitask", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--manifest-out", default="outputs/smoke/smoke_manifest.json")
    args = parser.parse_args()

    py = sys.executable
    steps: list[tuple[str, list[str]]] = []
    if not args.skip_data:
        steps.append(("build_smoke_datasets", [py, "scripts/build_smoke_datasets.py"]))

    steps.extend(
        [
            ("train_tfidf_smoke", [py, "scripts/train_tfidf_baseline.py", "--config", "configs/tfidf_smoke.json"]),
            ("evaluate_tfidf_smoke_robustness", [py, "scripts/evaluate_tfidf_robustness.py", "--config", "configs/tfidf_smoke.json", "--model", "outputs/smoke/tfidf_baseline/model.joblib", "--out-dir", "outputs/smoke/tfidf_baseline/robustness"]),
            ("train_textcnn_smoke", add_device([py, "scripts/train_textcnn.py", "--config", "configs/textcnn_char_smoke.json"], args.device)),
            ("evaluate_textcnn_smoke_original", add_device([py, "scripts/evaluate_model.py", "--checkpoint", "outputs/smoke/textcnn_char/model.pt", "--data", "data/smoke/supervised/test_original.csv", "--out-dir", "outputs/smoke/textcnn_char/eval_original"], args.device)),
            ("evaluate_textcnn_smoke_robustness", add_device([py, "scripts/evaluate_robustness.py", "--checkpoint", "outputs/smoke/textcnn_char/model.pt", "--robustness-dir", "data/smoke/robustness", "--out-dir", "outputs/smoke/textcnn_char/robustness"], args.device)),
        ]
    )

    if args.include_transformer:
        steps.extend(
            [
                ("train_transformer_smoke", add_device([py, "scripts/train_transformer.py", "--config", "configs/macbert_smoke.json"], args.device)),
                ("evaluate_transformer_smoke_original", add_device([py, "scripts/evaluate_transformer.py", "--config", "configs/macbert_smoke.json", "--model-dir", "outputs/smoke/macbert_base/best_model", "--data", "data/smoke/supervised/test_original.csv", "--out-dir", "outputs/smoke/macbert_base/eval_original"], args.device)),
                ("evaluate_transformer_smoke_robustness", add_device([py, "scripts/evaluate_transformer_robustness.py", "--config", "configs/macbert_smoke.json", "--model-dir", "outputs/smoke/macbert_base/best_model", "--robustness-dir", "data/smoke/robustness", "--out-dir", "outputs/smoke/macbert_base/robustness"], args.device)),
            ]
        )

    if args.include_multitask:
        steps.extend(
            [
                ("train_multitask_smoke", add_device([py, "scripts/train_multitask_transformer.py", "--config", "configs/macbert_multitask_elcf_smoke.json"], args.device)),
                ("evaluate_multitask_smoke_original", add_device([py, "scripts/evaluate_multitask_transformer.py", "--model-dir", "outputs/smoke/macbert_multitask_elcf/best_model", "--data", "data/smoke/supervised/test_original.csv", "--out-dir", "outputs/smoke/macbert_multitask_elcf/eval_original"], args.device)),
                ("evaluate_multitask_smoke_robustness", add_device([py, "scripts/evaluate_multitask_transformer_robustness.py", "--model-dir", "outputs/smoke/macbert_multitask_elcf/best_model", "--robustness-dir", "data/smoke/robustness", "--out-dir", "outputs/smoke/macbert_multitask_elcf/robustness"], args.device)),
            ]
        )

    results = []
    started = time.time()
    for name, command in steps:
        results.append(run_step(name, command, args.continue_on_error))

    manifest = {
        "project_root": PROJECT_ROOT.as_posix(),
        "elapsed_seconds": round(time.time() - started, 3),
        "args": vars(args),
        "steps": results,
        "note": "Smoke outputs are for server/pipeline validation only, not final reporting.",
    }
    out_path = PROJECT_ROOT / args.manifest_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved smoke manifest to {out_path}")

    failed = [row for row in results if row["returncode"] != 0]
    if failed:
        raise SystemExit(f"{len(failed)} smoke step(s) failed. See {out_path}")


if __name__ == "__main__":
    main()
