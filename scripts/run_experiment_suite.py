from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible first-stage experiment suite.")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-tfidf", action="store_true")
    parser.add_argument("--train-macbert", action="store_true", help="Run full MacBERT binary training.")
    parser.add_argument("--train-multitask", action="store_true", help="Run full ELCF-inspired multi-task training.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_prepare:
        run([py, "scripts/prepare_experiment_data.py"])
    if not args.skip_tfidf:
        run([py, "scripts/train_tfidf_baseline.py", "--config", "configs/tfidf_baseline.json"])
    if args.train_macbert:
        run([py, "scripts/train_transformer.py", "--config", "configs/macbert_binary.json", "--device", args.device])
    if args.train_multitask:
        run([py, "scripts/train_multitask_transformer.py", "--config", "configs/macbert_multitask_elcf.json", "--device", args.device])
    run([py, "scripts/validate_experiment_outputs.py", "--require-output", "tfidf_baseline"])
    run([py, "scripts/generate_experiment_report.py"])


if __name__ == "__main__":
    main()

