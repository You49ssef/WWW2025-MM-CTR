# WWW2025 MM-CTR — Task 1 & Task 2

Compliant single-model solution for the WWW2025 EReL@MIR Multimodal CTR
Prediction Challenge. Local validation **AUC = 0.7078**.

Everything runs inside one self-contained notebook:

- `src/MMCTR_Task12_Pipeline.ipynb` — full pipeline, top to bottom
- `submission/prediction.zip` — Codabench-ready predictions (`ID,Task1&2`,
  343,025 rows)
- `results/` — validation metrics and training histories

## Solution overview

Two **separate, disjoint** models trained in cascade, as required by the
Task 1&2 rules:

```
Task 1 (embeddings, no CTR labels)
  item_raw_feature (BERT 768d + CLIP 1024d + tags)
        │
        ▼
  MultimodalItemEncoder ──► 128-d embedding per item
        │
        ▼  replaces item_emb_d128 inside item_table
Task 2 (CTR model, end-to-end, single neural net)
  Baseline MLP  +  Residual Transformer
        │
        ▼
  pCTR = sigmoid(logit_base + scale * logit_residual)
```

## Architecture — Task 1: MultimodalItemEncoder

Learns one 128-dimensional embedding per item **without using CTR labels**
(contrastive + reconstruction objective only).

| Component | Details |
|---|---|
| Text encoder | Linear 768 → 512 → 128, ReLU, Dropout 0.2, LayerNorm |
| Image encoder | Linear 1024 → 512 → 128, ReLU, Dropout 0.2, LayerNorm |
| Tag encoder | tag embedding 32d → IDF-weighted mean pooling → MLP → 128d |
| Fusion | concat(3 × 128) → 256 → 128 (the final item embedding) |
| Projections | 128 → 64 heads for text/image contrastive loss |
| Decoders | reconstruct BERT (768d) and CLIP (1024d) from fused embedding |

**Loss** = InfoNCE contrastive(text ↔ image, temperature 0.07)
+ MSE reconstruction (weight 1.0)

**Training** : 15 epochs max, 90/10 item-level split, early stopping
(patience 4), AdamW lr 2e-4, batch 256, AMP, grad clip 1.0.
Output embeddings are L2-normalized; item id 0 stays zero padding.

## Architecture — Task 2: CTR predictor

A **single neural network** with two paths fused residually.

### A. Baseline MLP (non-sequential features)

```
Item candidate:
  item_table[384d] = [Task1 emb 128 | proj(BERT) 128 | proj(CLIP) 128]
  → ItemTower: Linear(384→256→128 GELU) + tag embedding → item_repr 128d

Collaborative features:
  user_embedding(64) + item_id_embedding(64)
  + likes_embedding(16) + views_embedding(16)

MLP: concat(288) → 256 GELU Dropout0.1 → 128 GELU Dropout0.1 → logit
```

### B. Residual Transformer (50-item history)

```
Per history item:
  item_tower(item) 128d + position_embedding(128d)
  + time_bucket_embedding(16d, 96 log buckets)
  → token 144d   (padding masked)

TransformerEncoder: 1 layer, d_model=144, 4 heads,
  ff=256, GELU, pre-norm, dropout 0.1

Target-aware pooling:
  attention_t = <encoder_out_t, item_candidate>   (dot product)
  → masked softmax → weighted sum → sequence_repr 128d
  → Linear pool → residual head (128→128 GELU Dropout → 1)
```

### C. Fusion

```
logit_final = logit_baseline + residual_scale * logit_residual
pCTR        = sigmoid(logit_final)
```

`residual_scale` is a **learnable parameter** (init 0.1).

## Training schedule

| Phase | What | Budget | Valid AUC |
|---|---|---:|---:|
| 0 | Feature cache (organizer embeddings) | — | — |
| 1 | Task 1 embedding encoder | 15 epochs | — |
| 2 | Baseline MLP | 3 full epochs, lr 3e-4 cosine | 0.6889 |
| 3 | Residual Transformer (baseline frozen) | 40 × 1000 steps, lr 1e-4 | 0.6987 |
| 4 | Joint fine-tune (all unfrozen) | 15 × 1000 steps, lr 3e-5 | 0.7027 |
| 5 | Fine-tune | 15 × 1000 steps, lr 1e-5 | 0.7039 |
| 6 | Learnable residual scale | 10 × 1000 steps, lr 1e-5 | 0.7041 |
| 7 | Residual +40 epochs (120 total) + fine-tunes | 40 + 15 + 15 + 10 × 1000 steps | **0.7078** |

Best checkpoint per phase is kept by validation AUC; test predictions are
regenerated from the best checkpoint only.

## Compliance (official Task 1&2 rules)

- Two **separate, disjoint** models trained in cascade — no joint
  embedding/CTR training, no CTR labels in Task 1.
- Only the 128-d `item_emb` slot is replaced; **no additional features**,
  data split unchanged.
- Single neural network for CTR — no tree models, no ensembles/blending.
- End-to-end training on the official train split; validation on the
  official valid split; no test-label usage.

## Data

Five Parquet files (MicroLens_1M_x2): `train`, `valid`, `test_unlabeled`,
`item_info`, `item_raw_feature`. Place them in `data/` locally, or attach
the Kaggle dataset `www2025-mm-ctr`.

## Reproduce

Open `src/MMCTR_Task12_Pipeline.ipynb` and run all cells top-to-bottom.

- **Kaggle**: GPU runtime (T4), attach the dataset. Full run ≈ 8–12 h;
  checkpoints in `artifacts/checkpoints/` allow `--resume` if the session
  times out.
- **Local**: Python 3.11 + CUDA GPU recommended. `pip install polars torch
  scikit-learn`.

Epoch budgets are configurable in the first code cell
(`EPOCHS_BASELINE`, `EPOCHS_RESIDUAL`, `EPOCHS_FT_*`).

## Results

| Model | AUC (local valid) |
|---|---:|
| Baseline NN (1 epoch, early version) | 0.6446 |
| + residual Transformer | 0.6550 |
| Strengthened baseline (3 epochs) | 0.6889 |
| + residual on organizer embeddings | 0.6982 |
| **Task 1&2 cascade (custom embeddings)** | **0.7002** |
| + joint fine-tune | 0.7027 |
| + lr 1e-5 fine-tune | 0.7039 |
| + learnable residual scale | 0.7041 |
| + residual epochs 80→120, re-fine-tuned | **0.7078** |

Local validation AUC — not a leaderboard score.
