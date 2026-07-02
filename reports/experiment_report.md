# Fraud Call Detection Experiment Report

Generated at: 2026-06-23T21:31:55

## Data Audit

- Dataset directory: `dataset`
- Output directory: `data/experiment`
- Train source rows: 14363, kept: 13635, filtered: 728
- Test source rows: 2677, kept: 2548, filtered: 129
- Split rows: {'train': 12271, 'valid': 1364, 'test_original': 2548, 'test_textfooler_attack': 2548}
- TextFooler exact row-alignment matches after cleaning: 2547 / 2548 labeled test rows
- TextFooler labeled original-text mismatches after cleaning: 1
- Unlabeled official test rows excluded from attack metrics: 129

Filtering rules:
- Rows with missing or unparsable is_fraud are excluded from supervised training and metrics.
- Rows with empty specific_dialogue_content after cleaning are excluded.
- TextFooler attack rows are aligned to the official test set by original row index.

## Main Metrics

| model | split | n_samples | accuracy | precision_fraud | recall_fraud | f1_fraud | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| macbert_binary | valid | 1364 | 0.998534 | 0.998638 | 0.998638 | 0.998638 | 629 | 1 | 1 | 733 |
| macbert_binary | test_original | 2548 | 0.999608 | 0.99928 | 1.0 | 0.99964 | 1160 | 1 | 0 | 1387 |
| macbert_binary | test_textfooler_attack | 2548 | 0.998823 | 0.997842 | 1.0 | 0.99892 | 1158 | 3 | 0 | 1387 |
| macbert_multitask_elcf | valid | 1364 | 0.997801 | 0.997279 | 0.998638 | 0.997958 | 628 | 2 | 1 | 733 |
| macbert_multitask_elcf | test_original | 2548 | 0.997645 | 0.999277 | 0.996395 | 0.997834 | 1160 | 1 | 5 | 1382 |
| macbert_multitask_elcf | test_textfooler_attack | 2548 | 0.991758 | 0.999269 | 0.98558 | 0.992377 | 1160 | 1 | 20 | 1367 |
| tfidf_baseline | train | 12271 | 1.0 | 1.0 | 1.0 | 1.0 | 5664 | 0 | 0 | 6607 |
| tfidf_baseline | valid | 1364 | 1.0 | 1.0 | 1.0 | 1.0 | 630 | 0 | 0 | 734 |
| tfidf_baseline | test_original | 2548 | 0.999608 | 0.99928 | 1.0 | 0.99964 | 1160 | 1 | 0 | 1387 |
| tfidf_baseline | test_textfooler_attack | 2548 | 0.999215 | 0.999279 | 0.999279 | 0.999279 | 1160 | 1 | 1 | 1386 |

## TextFooler Robustness

| model | n_aligned_samples | original_accuracy | attack_accuracy | accuracy_delta | original_recall_fraud | attack_recall_fraud | recall_fraud_delta | new_false_negatives_after_attack | new_false_positives_after_attack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| macbert_binary | 2548 | 0.999608 | 0.998823 | -0.000785 | 1.0 | 1.0 | 0.0 | 0 | 2 |
| macbert_multitask_elcf | 2548 | 0.997645 | 0.991758 | -0.005887 | 0.996395 | 0.98558 | -0.010815 | 15 | 0 |
| tfidf_baseline | 2548 | 0.999608 | 0.999215 | -0.000393 | 1.0 | 0.999279 | -0.000721 | 1 | 0 |

## Error Analysis

| model | split | n_samples | n_errors | false_negatives | false_positives | error_rate |
| --- | --- | --- | --- | --- | --- | --- |
| macbert_binary | test_original | 2548 | 1 | 0 | 1 | 0.000392 |
| macbert_binary | test_textfooler_attack | 2548 | 3 | 0 | 3 | 0.001177 |
| macbert_multitask_elcf | test_original | 2548 | 4 | 2 | 2 | 0.00157 |
| macbert_multitask_elcf | test_textfooler_attack | 2548 | 11 | 9 | 2 | 0.004317 |
| tfidf_baseline | test_original | 2548 | 1 | 0 | 1 | 0.000392 |
| tfidf_baseline | test_textfooler_attack | 2548 | 2 | 1 | 1 | 0.000785 |

Detailed examples are saved in reports/error_analysis.md.