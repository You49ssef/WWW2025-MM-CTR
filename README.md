# WWW2025 MM-CTR

Code and selected results for the WWW2025 multimodal CTR prediction project.

## Contents

- `src/`: data audit, training, checkpoint transfer, and submission-format scripts.
- `results/`: validation metrics and training histories.
- `submission/`: Codabench-ready `prediction.csv` and `prediction.zip`.

The dataset and model checkpoints are intentionally not included. Dataset files
are large, and the checkpoints exceed GitHub's 100 MB per-file limit. Keep the
dataset locally or in Kaggle. If checkpoints must be versioned, use Git LFS or
an appropriate model-artifact store.

## Data

Place the five Parquet files in `src/data/`:

- `train.parquet`
- `valid.parquet`
- `test_unlabeled.parquet`
- `item_info.parquet`
- `item_raw_feature.parquet`

Do not use the test labels; they are unavailable. The provided preprocessing
preserves item ID 0 as padding and keeps test predictions in input row order.

## Environment

Use Python 3.10+ and install dependencies:

```bash
python -m pip install -r requirements.txt
```

The training scripts use CUDA when available and otherwise fall back to CPU.
For large-scale training, a CUDA GPU is strongly recommended.

## Workflow

Run the dataset audit:

```bash
python src/phase0_dataset_audit.py
```

Train the baseline:

```bash
python src/phase1_mmctr_pipeline.py --data_dir src/data --out_dir src/artifacts --architecture baseline --epochs 1 --batch_size 512
```

Train a sequential residual model using the baseline checkpoint:

```bash
python src/phase3_checkpoint_transfer.py --architecture transformer --epochs 5 --batch_size 128 --lr 0.0001 --max_steps 1000
```

Train the LSTM residual model using the GRU residual checkpoint:

```bash
python src/phase4_lstm_checkpoint_transfer.py --epochs 5 --batch_size 128 --lr 0.0001 --max_steps 1000
```

Train LightGBM v2 (tabular features + history aggregates):

```bash
python src/phase6_lgbm_v2.py
```

The script checkpoints the booster every chunk of rounds into
`artifacts/lgbm_v2_model.txt`; resume with `src/phase6c_lgbm_resume.py`.
Kaggle/Colab entrypoint: `src/kaggle_lgbm_v2.py` (CPU only, writes
`prediction.zip` directly).

Training artifacts are written under `src/artifacts/`.
The checkpoint-transfer scripts require their preceding checkpoints to exist.

## Validation results

Validation results from the recorded experiments:

| Model | Training budget | AUC | LogLoss |
|---|---:|---:|---:|
| Baseline | Full train set, 1 epoch | 0.644562 | 0.479812 |
| Baseline + Transformer residual | 5 + 40 + 20 × 1,000 batches | 0.654999 | 0.476264 |
| Baseline + GRU residual | 40 × 1,000 batches | 0.645539 | 0.479511 |
| Baseline + GRU→LSTM residual | 39 × 1,000 batches | 0.645339 | 0.479560 |
| NN ensemble (3 transformer seeds) | — | 0.655431 | 0.476170 |
| LightGBM v1 (8 features) | 2,000 rounds | 0.720813 | 0.449866 |
| LightGBM v2 (14 features) | 1,250 trees | 0.740351 | 0.439621 |
| LightGBM v2 (14 features) | 2,250 trees | 0.747299 | 0.435821 |
| **Final blend (0.88 LGBM + 0.12 NN)** | — | **0.747759** | **0.436859** |
| Baseline (3 epochs, strengthened) | 3 full epochs | 0.688870 | — |
| + Transformer residual (org embeddings) | 40 + 20 fine-tune | 0.698174 | — |
| **Task 1&2 cascade: custom 128d embeddings + residual** | encoder 15 ep + 40 + 20 | 0.700189 | — |
| + Joint fine-tune (unfrozen baseline) | 15 epochs @ 3e-5 | 0.702679 | — |
| + Fine-tune @ 1e-5 (learnable residual scale) | 15 + 10 epochs | **0.704052** | — |

The **Task 1&2 compliant single-model** result is **AUC 0.7041** —
the `submission/prediction.zip` in this repo contains those predictions.
The LightGBM blend (0.7478) is kept for reference only; tree models and
ensembles are not allowed under the official Task 2 / Task1&2 rules.

These are local validation results, not competition leaderboard scores. Each
1,000-batch run uses 128 examples per batch; it is not a full pass over the
6.15-million-row training set.

## Codabench submission

`submission/prediction.zip` contains `prediction.csv` with columns
`ID,Task1&2` and 343,025 rows. The IDs are sequential (`0` through `343024`)
in test input order. The submission is the **Task 1&2 compliant**
single neural network: custom 128-d multimodal item embeddings
(`src/phase7_item_embedding.py`, trained without CTR labels) feeding the
baseline MLP + residual Transformer CTR model
(`src/phase3_checkpoint_transfer.py`, joint fine-tuned).

To reformat predictions after generating
`src/artifacts/submissions/baseline_transformer_residual_test_probabilities.npy`,
run:

```bash
python src/format_codabench_submission.py
```
