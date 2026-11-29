import itertools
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
SUBMISSIONS = OUT / "submissions"


def list_checkpoints() -> list[Path]:
    paths = sorted(CHECKPOINTS.glob("baseline_transformer_residual*_best.pt"))
    return [p for p in paths if not p.name.endswith(".bak")]


def load_model(checkpoint_path: Path, device):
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
        baseline, "transformer", metadata["sequence_length"]
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.inference_mode()
def valid_probs(model, device, batch_size=256):
    dataset = CTRDataset(CACHE, "valid", include_history=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    probs = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        probs.append(torch.sigmoid(model(batch)).float().cpu().numpy())
    return np.concatenate(probs)


def metrics(y, p):
    return {
        "auc": float(roc_auc_score(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }


def grid_weights(n: int, step: float = 0.1):
    if n == 1:
        yield (1.0,)
        return
    levels = np.arange(0.0, 1.0 + 1e-9, step)
    for combo in itertools.product(levels, repeat=n):
        if abs(sum(combo) - 1.0) < 1e-6:
            yield tuple(float(w) for w in combo)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = list_checkpoints()
    print("checkpoints:", [p.name for p in ckpts])
    if len(ckpts) < 2:
        print("Need at least 2 checkpoints to ensemble")
        return

    labels = np.load(CACHE / "valid_label.npy", mmap_mode="r")
    labels = np.asarray(labels)

    valid = {}
    test = {}
    singles = {}
    for path in ckpts:
        tag = path.name.replace("baseline_transformer_residual", "").replace("_best.pt", "").strip("_") or "main"
        model = load_model(path, device)
        p = valid_probs(model, device)
        valid[tag] = p
        np.save(OUT / f"ens_valid_{tag}.npy", p)
        singles[tag] = metrics(labels, p)
        print(tag, json.dumps(singles[tag]))
        del model
        torch.cuda.empty_cache()

    # test probs: derive tag -> submission npy name
    for tag in valid:
        suffix = "" if tag == "main" else f"_{tag}"
        test_path = SUBMISSIONS / f"baseline_transformer_residual{suffix}_test_probabilities.npy"
        if test_path.exists():
            test[tag] = np.load(test_path)
        else:
            print(f"missing test probs for {tag}: {test_path.name}")

    common = [t for t in valid if t in test]
    best = None
    for weights in grid_weights(len(common), step=0.1):
        blend_v = sum(w * valid[t] for w, t in zip(weights, common))
        m = metrics(labels, blend_v)
        m["weights"] = {t: w for t, w in zip(common, weights)}
        if best is None or m["auc"] > best["auc"] or (
            m["auc"] == best["auc"] and m["logloss"] < best["logloss"]
        ):
            best = m
    print("best_blend", json.dumps(best, indent=2))
    (OUT / "seed_ensemble_validation.json").write_text(json.dumps(best, indent=2))

    single_best_tag = max(singles, key=lambda t: singles[t]["auc"])
    if best["auc"] > singles[single_best_tag]["auc"]:
        blend_t = sum(
            best["weights"][t] * test[t] for t in common if best["weights"][t] > 0
        )
        blend_t = np.nan_to_num(blend_t, nan=0.5, posinf=1.0, neginf=0.0)
        np.save(SUBMISSIONS / "seed_ensemble_test_probabilities.npy", blend_t)
        print("saved seed_ensemble_test_probabilities.npy", len(blend_t))
    else:
        print("No ensemble improvement; best single:", single_best_tag)


if __name__ == "__main__":
    main()
