# MacBERT + ELCF-inspired Multi-task Extension Notes

## Summary

The original `macbert_multitask_elcf` implementation used a shared MacBERT encoder plus three linear heads. That was a valid multi-task baseline, but it did not yet realize the core intuition usually associated with local-context-focus style methods: concentrate on task-relevant local evidence, then fuse it with global semantics and let auxiliary tasks feed back into the main decision.

This revision upgrades the architecture while keeping the same formal data boundary and task definitions from `PROJECT_GOAL.md`.

## Design adjustments

1. Local-focus pooling
   The model now scores each token conditioned on the global pooled representation, then builds a weighted local representation over the valid tokens. This is the closest project-appropriate analogue to LCF-style local evidence selection without introducing aspect annotations that do not exist in the fraud-call dataset.

2. Global-local gated fusion
   The global pooled representation and the learned local representation are fused through a sigmoid gate. This keeps compatibility with MacBERT's sentence-level semantics while allowing the model to amplify concentrated scam cues such as urgency, credential requests, transfer instructions, and identity claims.

3. Auxiliary-feedback fusion
   Auxiliary logits for `fraud_type` and `interaction_strategy` are converted to soft distributions and projected back into the main task representation. This makes the multi-task design closer to a label-feedback idea instead of treating auxiliary heads as fully isolated losses.

4. Optional uncertainty-weighted multi-task loss
   The training script now supports learned uncertainty weights for the main and auxiliary losses. This avoids hard-coding a fixed balance when auxiliary labels are easier or noisier than the binary fraud label.

## Practical implications

- Historical artifacts in `outputs/macbert_multitask_elcf/` were produced by the earlier linear-head variant and should not be interpreted as results for the upgraded architecture.
- A lightweight debug run has already validated the new forward, backward, checkpoint-save, and checkpoint-reload path under `outputs/macbert_multitask_elcf/debug_64/`.
- Formal comparison still requires a full retraining run on GPU using `configs/macbert_multitask_elcf.json`.

## Recommended next step

Run a fresh formal training pass and regenerate the report so the repository's published metrics correspond to the upgraded architecture.
