# VLMBCA

**Vision-Language Modeling for Presumptive Bacterial Colony Characterization on Selective and Differential Agar Media**

Revision research artifact for BMC Microbiology. This is an exploratory research prototype, not a clinical diagnostic system.

## Reproduce the completed repository audit (CPU only)

Python 3.11+ is recommended (NumPy 2.3.5 requires Python 3.11 or newer).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt
python audit/repository_audit.py
python audit/test_audit.py
```

The audit uses the unmodified raw JSONL, SHA-256 recorded in the output. It produces the following revision results:

| Measure | Verified value |
|---|---:|
| Raw records / distinct IDs | 16,501 / 16,501 |
| Unique source filenames / classes | 592 / 10 |
| Structurally conforming records | 16,497 |
| Illustrative row split (train/test records) | 14,025 / 2,476 |
| Test filenames also in train | 588/588 |
| Filename-disjoint metadata split (train/test filenames) | 503/89 |
| Metadata-only correct predictions | 54/89 |
| Accuracy | 60.67% |
| Balanced accuracy | 60.00% |
| Macro-F1 | 50.92% |

The oracle-medium-only rule uses true medium metadata inferred from the source filename, with class-majority choices learned on training filenames only. It is **not a VLM classifier**. The row split is illustrative and is **not** the historical training/test split. One physical plate per class prevents independent-plate validation. The complete deterministic split, predictions and confusion matrix are in `audit/audit_results.json`.

## Contents

- `annotations/conversations.jsonl`: original raw annotation file (not the historical quality-filtered split or verified morphology labels).
- `audit/repository_audit.py`: executable NumPy audit.
- `audit/audit_results.json`: regenerated results, partition and predictions.
- `audit/test_audit.py`: verifies exact revision counts, matrix and metrics.
- `legacy/1_code/`: original scripts preserved byte-for-byte for transparency, **not** verified reproductions of the historical benchmark.
- `docs/LEGACY.md`: known limitations and prerequisites of original scripts.

## Data sources

- Curated dataset: https://github.com/ucerd/bacterial-colony-dataset
- Full dataset archive: https://doi.org/10.5281/zenodo.18620619
- Companion article: https://doi.org/10.1038/s41598-026-80410-7

The images, original historical split manifest, exact training checkpoint, paired model predictions and individual expert ratings are not included here. No new VLM inference, morphology accuracy, masking experiments, or paired significance tests are claimed. The historical BLEU/ROUGE and ablation summaries must not be treated as newly replicated results.

The original source archive also contained diagrams and an earlier manuscript; those are not included in this source-code release. Preserve the original archive separately. Rights and license for redistribution should be confirmed by the authors before publication; a software/data license has not been inferred.
