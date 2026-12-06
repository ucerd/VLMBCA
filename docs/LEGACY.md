# Original implementation: provenance, prerequisites and limitations

These files are copied unchanged from the supplied source archive. Retaining the original implementation is important because the manuscript explicitly distinguishes its row-level split and L40S-targeted settings from the historical report.

| File | Status |
|---|---|
| train.py | Historical alternative implementation; row-level train/test split; PNG-only image indexing; uses split called test for checkpoint selection. Not a validated historical run. |
| evaluate.py | Exploratory four-species evaluator; samples raw annotations without a held-out manifest. Not the ten-class VLM benchmark. |
| app.py | Prototype Chainlit interface; needs model weights and configured paths. |
| conf_matrix.py / con_matrix.py | Illustrative plotting scripts with pre-entered matrices; **not empirical model predictions** and not evidence for reported accuracy. |
| duplicate.py / editfiles.py | Historical annotation utilities. Do not run them on the released raw file; use a separate working copy. |
| requirements.txt | Original limited interface requirements; not a dependency lock for GPU training/evaluation. |

The GPU implementation has been syntax-checked only. It needs a compatible PyTorch/CUDA, Transformers, PEFT, Accelerate, bitsandbytes, datasets, Pillow, NumPy, matplotlib, seaborn, scikit-learn, Chainlit, OpenCV and scikit-image environment, source images and applicable checkpoints. Exact historical software versions were not supplied; no tested GPU environment is asserted.

For future model experiments, use a verified filename-disjoint manifest and separate validation set, include PNG and JPEG images, keep paired predictions and independent replicated cultures, and do not select checkpoints using the final test partition. The deterministic audit partition is a within-plate metadata experiment, not an independent biological test set. No retrospective rewriting of the original scripts can establish historical reproducibility.
