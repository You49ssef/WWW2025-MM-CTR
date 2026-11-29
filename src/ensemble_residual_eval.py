import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader

from phase1_mmctr_pipeline import CTRDataset, HybridCTR, make_loader
from phase3_checkpoint_transfer import BaselineResidualSequential


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
CACHE = OUT / "cache"
CHECKPOINTS = OUT / "checkpoints"


def load_residual(architecture: str, device: torch.device):
    metadata = json.loads((CACHE / "metadata.json").read_text())
    item_table = np.load(CACHE / "item_table.npy", mmap_mode="r")
    tag_table = np.load(CACHE / "item_tags.npy", mmap_mode="r")
    baseline = HybridCTR(
        "baseline", np.asarray(item_table), np.asarray(tag_table), metadata
    )
    baseline_ckpt = torch.load(CHECKPOINTS / "baseline_best.pt", map_location=device)
    baseline.load_state_dict(baseline_ckpt["model_state"])
    baseline.to(device).eval()
    model = BaselineResidualSequential(
        baseline, architecture, metadata["sequence_length"]
    ).to(device)
    ckpt = torch.load(
        CHECKPOINTS / f"baseline_{architecture}_residual_best.pt",
        map_location=device,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.inference_mode()
def valid_probs(model, device, batch_size=256):
    dataset = CTRDataset(CACHE, "valid", include_history=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    probs, labels = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        logits = model(batch)
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        labels.append(batch["label"].float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels)


def metrics(y, p):
    return {
        "auc": float(roc_auc_score(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    labels = None
    for arch in ("transformer", "gru"):
        model = load_residual(arch, device)
        probs, labels = valid_probs(model, device)
        np.save(OUT / f"baseline_{arch}_residual_valid_probabilities.npy", probs)
        results[arch] = probs
        print(arch, json.dumps(metrics(labels, probs)))
        del model
        torch.cuda.empty_cache()

    best = None
    for w in np.arange(0.0, 1.01, 0.05):
        blend = w * results["transformer"] + (1 - w) * results["gru"]
        m = metrics(labels, blend)
        m["weight_transformer"] = float(w)
        if best is None or m["auc"] > best["auc"]:
            best = m
    print("best_blend", json.dumps(best, indent=2))
    (OUT / "residual_ensemble_validation.json").write_text(json.dumps(best, indent=2))

    if best["auc"] > 0.6538434131811584:
        t_test = np.load(OUT / "submissions" / "baseline_transformer_residual_test_probabilities.npy")
        g_test = np.load(OUT / "submissions" / "baseline_gru_residual_test_probabilities.npy")
        blend_test = best["weight_transformer"] * t_test + (1 - best["weight_transformer"]) * g_test
        np.save(OUT / "submissions" / "residual_ensemble_test_probabilities.npy", blend_test)
        print("saved ensemble test probs", len(blend_test), float(blend_test.min()), float(blend_test.max()))


if __name__ == "__main__":
    main()
