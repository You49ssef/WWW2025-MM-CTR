"""Task 1: learn custom 128D multimodal item embeddings (no CTR labels).

Trains a MultimodalItemEncoder on item_raw_feature (BERT/CLIP/tags) with a
contrastive + reconstruction objective, then writes:
  - artifacts/cache/task1_embeddings.npy  (NUM_ITEMS, 128)
  - artifacts/cache/item_table_custom.npy (item_table with emb replaced)
The original item_table.npy is backed up to item_table_org.npy.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "artifacts" / "cache"
DATA_DIR = None


def find_data_dir() -> Path:
    for candidate in (ROOT / "data", ROOT):
        if (candidate / "item_raw_feature.parquet").exists():
            return candidate
    for base in (Path("/kaggle/input"),):
        if base.exists():
            for match in base.rglob("item_raw_feature.parquet"):
                return match.parent
    raise FileNotFoundError("Dataset directory not found")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ItemDataset(Dataset):
    def __init__(self, text, image, tags, ids):
        self.text = text
        self.image = image
        self.tags = tags
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        iid = int(self.ids[idx])
        return self.text[iid], self.image[iid], self.tags[iid]


class MultimodalItemEncoder(nn.Module):
    def __init__(self, idf_weights, num_tags, text_dim, image_dim,
                 tag_dim=32, embedding_dim=128, projection_dim=64):
        super().__init__()
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, embedding_dim), nn.LayerNorm(embedding_dim))
        self.image_encoder = nn.Sequential(
            nn.Linear(image_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, embedding_dim), nn.LayerNorm(embedding_dim))
        self.tag_embedding = nn.Embedding(num_tags, tag_dim, padding_idx=0)
        self.register_buffer("idf_weights", idf_weights.detach().clone())
        self.tag_encoder = nn.Sequential(
            nn.Linear(tag_dim, 64), nn.ReLU(), nn.Linear(64, embedding_dim),
            nn.LayerNorm(embedding_dim))
        self.text_projection = nn.Sequential(
            nn.Linear(embedding_dim, 128), nn.ReLU(),
            nn.Linear(128, projection_dim))
        self.image_projection = nn.Sequential(
            nn.Linear(embedding_dim, 128), nn.ReLU(),
            nn.Linear(128, projection_dim))
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 3, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, embedding_dim), nn.LayerNorm(embedding_dim))
        self.text_decoder = nn.Sequential(
            nn.Linear(embedding_dim, 256), nn.ReLU(),
            nn.Linear(256, text_dim))
        self.image_decoder = nn.Sequential(
            nn.Linear(embedding_dim, 256), nn.ReLU(),
            nn.Linear(256, image_dim))

    def forward(self, text, image, tags):
        zt = self.text_encoder(text)
        zi = self.image_encoder(image)
        tag_vec = self.tag_embedding(tags)
        weights = self.idf_weights[tags] * (tags != 0).float()
        pooled = (tag_vec * weights.unsqueeze(-1)).sum(1) / weights.sum(
            1, keepdim=True).clamp_min(1e-8)
        zg = self.tag_encoder(pooled)
        fused = self.fusion(torch.cat([zt, zi, zg], dim=1))
        return {
            "embedding": fused,
            "p_text": self.text_projection(zt),
            "p_image": self.image_projection(zi),
            "reconstructed_text": self.text_decoder(fused),
            "reconstructed_image": self.image_decoder(fused),
        }


def contrastive_loss(a, b, temperature=0.07):
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    logits = a @ b.T / temperature
    labels = torch.arange(a.size(0), device=a.device)
    return (F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)) / 2


def task1_loss(out, text, image, recon_weight=1.0):
    lc = contrastive_loss(out["p_text"], out["p_image"])
    lr = (F.mse_loss(out["reconstructed_text"], text)
          + F.mse_loss(out["reconstructed_image"], image))
    return lc + recon_weight * lr, {"contrastive": lc.detach(),
                                    "reconstruction": lr.detach()}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--recon_weight", type=float, default=1.0)
    return p.parse_known_args()[0]


@torch.no_grad()
def encode_all(model, text_tensor, image_tensor, tags_tensor, ids, device,
               batch_size=1024):
    model.eval()
    result = np.zeros((int(ids.max()) + 1, 128), dtype=np.float32)
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start:start + batch_size]
        out = model(
            text_tensor[batch_ids].to(device),
            image_tensor[batch_ids].to(device),
            tags_tensor[batch_ids].to(device),
        )
        result[batch_ids] = out["embedding"].cpu().numpy()
    return result


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    data_dir = find_data_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    metadata = json.loads((CACHE / "metadata.json").read_text())
    num_items = metadata["max_item_id"] + 1

    raw = pl.read_parquet(data_dir / "item_raw_feature.parquet").sort("item_id")
    item_ids = raw["item_id"].to_numpy().astype(np.int64)
    text_raw = np.stack(raw["txt_emb_BERT"].to_numpy()).astype(np.float32)
    image_raw = np.stack(raw["img_emb_CLIPRN50"].to_numpy()).astype(np.float32)
    tag_lists = raw["item_tags"].to_list()
    text_dim, image_dim = text_raw.shape[1], image_raw.shape[1]

    max_tags = max(len(t) for t in tag_lists)
    num_tags = int(max(max(t) if t else 0 for t in tag_lists)) + 1

    text_full = np.zeros((num_items, text_dim), dtype=np.float32)
    image_full = np.zeros((num_items, image_dim), dtype=np.float32)
    tag_full = np.zeros((num_items, max_tags), dtype=np.int64)
    text_full[item_ids] = text_raw
    image_full[item_ids] = image_raw
    for iid, tags in zip(item_ids, tag_lists):
        if tags:
            tag_full[iid, :len(tags)] = tags

    # normalization stats on real items only
    text_mean = text_raw.mean(axis=0, keepdims=True)
    text_std = text_raw.std(axis=0, keepdims=True).clip(1e-6)
    image_mean = image_raw.mean(axis=0, keepdims=True)
    image_std = image_raw.std(axis=0, keepdims=True).clip(1e-6)
    text_norm = np.zeros_like(text_full)
    image_norm = np.zeros_like(image_full)
    text_norm[item_ids] = (text_raw - text_mean) / text_std
    image_norm[item_ids] = (image_raw - image_mean) / image_std

    df_tag = np.zeros(num_tags, dtype=np.int64)
    for tags in tag_lists:
        for tag in set(tags):
            if tag != 0:
                df_tag[tag] += 1
    n_items = len(item_ids)
    idf = np.zeros(num_tags, dtype=np.float32)
    valid_ids = np.where(df_tag > 0)[0]
    idf[valid_ids] = (np.log((1 + n_items) / (1 + df_tag[valid_ids])) + 1.0)

    text_tensor = torch.from_numpy(text_norm)
    image_tensor = torch.from_numpy(image_norm)
    tags_tensor = torch.from_numpy(tag_full).long()
    idf_tensor = torch.from_numpy(idf).float().to(device)

    rng = np.random.default_rng(args.seed)
    all_ids = item_ids.copy()
    rng.shuffle(all_ids)
    cut = int(0.90 * len(all_ids))
    train_ids, valid_ids = all_ids[:cut], all_ids[cut:]

    train_loader = DataLoader(
        ItemDataset(text_norm, image_norm, tag_full, train_ids),
        batch_size=args.batch_size, shuffle=True, num_workers=2,
        pin_memory=True, drop_last=True)
    valid_loader = DataLoader(
        ItemDataset(text_norm, image_norm, tag_full, valid_ids),
        batch_size=args.batch_size, shuffle=False, num_workers=2,
        pin_memory=True)

    model = MultimodalItemEncoder(
        idf_tensor, num_tags, text_dim, image_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val = float("inf")
    patience = 0
    history = []
    best_path = CACHE / "task1_encoder_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        t0 = time.time()
        for text_b, image_b, tags_b in train_loader:
            text_b = text_b.to(device, non_blocking=True)
            image_b = image_b.to(device, non_blocking=True)
            tags_b = tags_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(text_b, image_b, tags_b)
                loss, _ = task1_loss(out, text_b, image_b,
                                     args.recon_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.detach()) * len(text_b)

        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for text_b, image_b, tags_b in valid_loader:
                text_b = text_b.to(device)
                image_b = image_b.to(device)
                tags_b = tags_b.to(device)
                out = model(text_b, image_b, tags_b)
                loss, _ = task1_loss(out, text_b, image_b,
                                     args.recon_weight)
                val_sum += float(loss.detach()) * len(text_b)

        train_loss = train_sum / len(train_ids)
        val_loss = val_sum / len(valid_ids)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "valid_loss": val_loss,
                        "seconds": time.time() - t0})
        print(json.dumps(history[-1]))
        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save({"model_state": model.state_dict(),
                        "num_tags": num_tags, "text_dim": text_dim,
                        "image_dim": image_dim,
                        "max_tags": max_tags}, best_path)
        else:
            patience += 1
            if patience >= args.patience:
                print("early stopping")
                break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    embeddings = encode_all(model, text_tensor, image_tensor, tags_tensor,
                            item_ids, device)
    # L2-normalize rows to match item_emb_d128 preprocessing convention
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-8)
    embeddings[0] = 0.0
    np.save(CACHE / "task1_embeddings.npy", embeddings)
    print("saved task1_embeddings.npy", embeddings.shape)

    # Build custom item_table: replace first 128 dims (item_emb_d128)
    item_table = np.load(CACHE / "item_table.npy")
    org_path = CACHE / "item_table_org.npy"
    if not org_path.exists():
        np.save(org_path, item_table)
        print("backed up item_table.npy -> item_table_org.npy")
    custom = item_table.copy()
    custom[:, :128] = embeddings
    np.save(CACHE / "item_table_custom.npy", custom)
    print("saved item_table_custom.npy", custom.shape)

    (CACHE / "task1_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
