from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("openpyxl", "openpyxl"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("tqdm", "tqdm"),
    ("tabulate", "tabulate"),
]


def package_status(import_name: str, dist_name: str) -> dict[str, Any]:
    try:
        importlib.import_module(import_name)
        available = True
        error = ""
    except Exception as exc:
        available = False
        error = f"{type(exc).__name__}: {exc}"
    try:
        version = metadata.version(dist_name)
    except Exception:
        version = ""
    return {
        "package": dist_name,
        "import_name": import_name,
        "available": available,
        "version": version,
        "error": error,
    }


def torch_runtime() -> dict[str, Any]:
    status: dict[str, Any] = {
        "available": False,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
        "mps_available": False,
    }
    try:
        import torch

        status["available"] = True
        status["version"] = getattr(torch, "__version__", "")
        status["cuda_available"] = bool(torch.cuda.is_available())
        status["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        status["cuda_devices"] = [
            torch.cuda.get_device_name(i) for i in range(int(status["cuda_device_count"]))
        ]
        if hasattr(torch.backends, "mps"):
            status["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def dataset_status() -> list[dict[str, Any]]:
    paths = [
        "data/experiment/supervised/train.csv",
        "data/experiment/supervised/valid.csv",
        "data/experiment/supervised/test_original.csv",
        "data/experiment/robustness/test_original.csv",
        "data/experiment/manifest.csv",
        "data/experiment/auxiliary_label_map.json",
        "configs/macbert_base.json",
        "configs/macbert_augmented.json",
        "configs/macbert_smoke.json",
        "configs/macbert_multitask_elcf.json",
        "configs/macbert_multitask_elcf_augmented.json",
        "configs/macbert_multitask_elcf_smoke.json",
        "configs/textcnn_char.json",
        "configs/textcnn_char_augmented.json",
        "configs/textcnn_char_smoke.json",
        "configs/tfidf_baseline.json",
        "configs/tfidf_smoke.json",
    ]
    rows = []
    for rel_path in paths:
        path = PROJECT_ROOT / rel_path
        rows.append(
            {
                "path": rel_path,
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
            }
        )
    return rows


def build_report() -> dict[str, Any]:
    package_rows = [package_status(import_name, dist_name) for import_name, dist_name in REQUIRED_PACKAGES]
    return {
        "project_root": PROJECT_ROOT.as_posix(),
        "python": {
            "executable": sys.executable,
            "version": sys.version.replace("\n", " "),
            "platform": platform.platform(),
        },
        "packages": package_rows,
        "torch_runtime": torch_runtime(),
        "datasets": dataset_status(),
    }


def print_report(report: dict[str, Any]) -> None:
    print(f"Project root: {report['project_root']}")
    print(f"Python: {report['python']['executable']}")
    print(f"Version: {report['python']['version']}")
    print("\nPackages:")
    for row in report["packages"]:
        state = "OK" if row["available"] else "MISSING"
        version = row["version"] or "-"
        print(f"  {state:7} {row['package']:16} {version}")
        if row["error"]:
            print(f"          {row['error']}")

    runtime = report["torch_runtime"]
    print("\nTorch runtime:")
    print(f"  torch available: {runtime.get('available')}")
    print(f"  cuda available: {runtime.get('cuda_available')}")
    print(f"  cuda devices: {runtime.get('cuda_devices')}")
    print(f"  mps available: {runtime.get('mps_available')}")

    print("\nProject files:")
    for row in report["datasets"]:
        state = "OK" if row["exists"] else "MISSING"
        print(f"  {state:7} {row['path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check project dependencies, device availability, and required files.")
    parser.add_argument("--out", default="outputs/environment_report.json")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if required packages or files are missing.")
    args = parser.parse_args()

    report = build_report()
    print_report(report)

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved environment report to {out_path}")

    missing_packages = [row["package"] for row in report["packages"] if not row["available"]]
    missing_files = [row["path"] for row in report["datasets"] if not row["exists"]]
    if args.strict and (missing_packages or missing_files):
        raise SystemExit(
            "Environment check failed. "
            f"Missing packages: {missing_packages or 'none'}; missing files: {missing_files or 'none'}"
        )


if __name__ == "__main__":
    main()
