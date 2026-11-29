import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from phase1_mmctr_pipeline import CTRDataset, HybridCTR, make_loader
from phase3_checkpoint_transfer import BaselineResidualSequential


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
CACHE = OUT / "cache"
CHECKPOINTS = OUT / "checkpoints"
BASELINE_CHECKPOINT = CHECKPOINTS / "baseline_best.pt"
RESIDUAL_CHECKPOINT = CHECKPOINTS / "baseline_transformer_residual_best.pt"
AUX_WEIGHT = 0.3


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultitaskResidual(nn.Module):
    def __init__(self, residual: BaselineResidualSequential):
        super().__init__()
        self.residual = residual
        dim = 128
        self.likes_head = nn.Linear(dim, 10)
        self.views_head = nn.Linear(dim, 10)

    def forward(self, batch: dict):
        seq_repr = self.residual.sequence_repr(batch)
        click_logit = self.residual.residual_head(seq_repr).squeeze(-1)
        return (
            self.residual.baseline_logit(batch).detach()
            + self.residual.residual_scale * click_logit,
            self.likes_head(seq_repr),
            self.views_head(seq_repr),
        )


def patch_residual_helpers(residual: BaselineResidualSequential) -> None:
    def sequence_repr(self, batch: dict) -> torch.Tensor:
        valid_mask = batch["hist"].ne(0)
        history_item = self.baseline.item_tower(batch["hist"].clamp(min=0))
        time_token = self.time_embedding(
            self.time_buckets(batch["timestamp"], batch["hist_ts"])
        )
        position = torch.arange(
            batch["hist"].size(1), device=batch["hist"].device
        )
        position_token = self.position_embedding(position).unsqueeze(0)
        sequence_input = torch.cat(
            (history_item + position_token, time_token), dim=-1
        )
        sequence_input = sequence_input.masked_fill(
            ~valid_mask.unsqueeze(-1), 0
        )
        if self.architecture == "gru":
            lengths = valid_mask.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                sequence_input, lengths, batch_first=True, enforce_sorted=False
            )
            packed_output, _ = self.sequence_encoder(packed)
            sequence_output, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=batch["hist"].size(1),
            )
        else:
            sequence_output = self.sequence_encoder(
                sequence_input, src_key_padding_mask=~valid_mask
            )
            sequence_output = self.sequence_projector(sequence_output)
        target_item = self.baseline.item_tower(batch["item"])
        target_expanded = target_item.unsqueeze(1).expand(
            -1, sequence_output.size(1), -1
        )
        attention = torch.einsum(
            "btd,btd->bt", sequence_output, target_expanded
        )
        attention = attention.masked_fill(
            ~valid_mask, torch.finfo(attention.dtype).min
        )
        weights = torch.softmax(attention, dim=1)
        sequence_repr = torch.bmm(
            weights.unsqueeze(1), sequence_output
        ).squeeze(1)
        return self.sequence_pool(sequence_repr)

    def baseline_logit(self, batch: dict) -> torch.Tensor:
        return self.baseline(batch)

    residual.sequence_repr = sequence_repr.__get__(residual, BaselineResidualSequential)
    residual.baseline_logit = baseline_logit.__get__(residual, BaselineResidualSequential)


@torch.inference_mode()
def evaluate(model: MultitaskResidual, loader: DataLoader, device) -> dict:
    model.eval()
    logits, labels = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        logits.append(model(batch)[0].float().cpu().numpy())
        labels.append(batch["label"].float().cpu().numpy())
    logits = np.concatenate(logits)
    labels = np.concatenate(labels)
    probs = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
    return {
        "auc": float(roc_auc_score(labels, probs)),
        "logloss": float(log_loss(labels, probs, labels=[0, 1])),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--aux_weight", type=float, default=AUX_WEIGHT)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    metadata = json.loads((CACHE / "metadata.json").read_text())
    item_table = np.load(CACHE / "item_table.npy", mmap_mode="r")
    tag_table = np.load(CACHE / "item_tags.npy", mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    baseline = HybridCTR(
        "baseline", np.asarray(item_table), np.asarray(tag_table), metadata
    )
    baseline_ckpt = torch.load(BASELINE_CHECKPOINT, map_location=device)
    baseline.load_state_dict(baseline_ckpt["model_state"])
    baseline.to(device)
    baseline.eval()

    residual = BaselineResidualSequential(
        baseline, "transformer", metadata["sequence_length"]
    ).to(device)
    patch_residual_helpers(residual)
    ckpt = torch.load(RESIDUAL_CHECKPOINT, map_location=device)
    residual.load_state_dict(ckpt["model_state"], strict=True)

    model = MultitaskResidual(residual).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    train_dataset = CTRDataset(CACHE, "train", include_history=True)
    valid_dataset = CTRDataset(CACHE, "valid", include_history=True)
    train_loader = make_loader(train_dataset, args.batch_size, shuffle=True)
    valid_loader = make_loader(valid_dataset, args.batch_size, shuffle=False)

    best_auc = float(ckpt.get("best_auc", -1.0))
    print(f"Starting multitask fine-tune from AUC {best_auc:.6f}")
    history = []
    history_path = OUT / "multitask_residual_history.json"
    best_path = CHECKPOINTS / "baseline_transformer_multitask_best.pt"

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        rows = 0
        start = time.time()
        for step, batch in enumerate(train_loader):
            if step >= args.max_steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                logits, likes_logits, views_logits = model(batch)
                loss = bce(logits, batch["label"])
                loss = loss + args.aux_weight * ce(
                    likes_logits, batch["likes"].long()
                )
                loss = loss + args.aux_weight * ce(
                    views_logits, batch["views"].long()
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            n = batch["label"].size(0)
            running += float(loss.detach()) * n
            rows += n
            if step and step % 200 == 0:
                print(f"mt epoch={epoch + 1} step={step} loss={running / rows:.6f}")

        metrics = evaluate(model, valid_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": running / max(rows, 1),
            "auc": metrics["auc"],
            "logloss": metrics["logloss"],
            "rows": rows,
            "seconds": time.time() - start,
        }
        history.append(record)
        print(json.dumps(record, indent=2))
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "best_auc": best_auc,
                    "config": vars(args),
                },
                best_path,
            )
            print(f"Saved multitask best: AUC={best_auc:.6f}")

    history_path.write_text(json.dumps(history, indent=2))

    if best_path.exists():
        write_test_predictions(model, best_path, device, args.batch_size, args.amp)


@torch.inference_mode()
def write_test_predictions(model, checkpoint_path, device, batch_size, amp):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    test_dataset = CTRDataset(CACHE, "test", include_history=True)
    test_loader = make_loader(test_dataset, batch_size, shuffle=False)
    probs = []
    for batch in test_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(batch)[0]
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    probs = np.nan_to_num(np.concatenate(probs), nan=0.5, posinf=1.0, neginf=0.0)
    sub = OUT / "submissions"
    sub.mkdir(parents=True, exist_ok=True)
    np.save(sub / "multitask_test_probabilities.npy", probs)
    print(f"Saved multitask test predictions: rows={len(probs)}")


if __name__ == "__main__":
    main()
