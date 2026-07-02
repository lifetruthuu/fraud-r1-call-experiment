# Experiment Status

Current implementation status:

- Formal dataset preparation from `dataset/`: implemented.
- TF-IDF baseline training and TextFooler robustness evaluation: implemented.
- MacBERT binary training/evaluation/prediction scripts: implemented.
- ELCF-inspired multi-task MacBERT extension: implemented.
- Multi-task architecture upgraded to local-focus pooling + auxiliary-feedback fusion + optional uncertainty-weighted loss; historical outputs under `outputs/macbert_multitask_elcf/` were produced by the earlier linear-head variant and should be treated as stale until retrained.
- Report generation and output validation: implemented.

The TF-IDF suite is intended as the fast reproducibility check. MacBERT scripts use the local model path `models/chinese-macbert-base` and should be run on GPU when available.

