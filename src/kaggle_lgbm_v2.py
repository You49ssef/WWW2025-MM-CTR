"""Kaggle training script: LightGBM v2 for WWW2025 MM-CTR.

Reads parquet files from /kaggle/input, builds the 14-feature matrix,
trains LightGBM in chunks with checkpoint saves to /kaggle/working.

Usage in a Kaggle notebook:
    !python kaggle_lgbm_v2.py            # train from scratch
    !python kaggle_lgbm_v2.py --resume   # continue from saved model
"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb

KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("output")
WORK.mkdir(parents=True, exist_ok=True)
MODEL_PATH = WORK / "lgbm_v2_model.txt"
MAX_USER = 1_000_000
HIST_LEN = 50

FEATURE_NAMES = [
    "user", "item", "likes", "views", "ts_hour", "ts_dow", "hist_len",
    "last_item", "item_freq", "user_freq", "item_in_hist", "recency_log",
    "last_item_likes", "last_item_views",
]
CATEGORICAL_IDX = [0, 1, 7]


def find_data_dir() -> Path:
    for candidate in (
        KAGGLE_INPUT / "datasets" / "joseph49" / "www2025-mm-ct",
        KAGGLE_INPUT,
    ):
        if (candidate / "train.parquet").exists():
            return candidate
        match = next(candidate.glob("**/train.parquet"), None)
        if match is not None:
            return match.parent
    for local in (Path("data"), Path(".")):
        if (local / "train.parquet").exists():
            return local
    raise FileNotFoundError("train.parquet not found")


def load_frame(data_dir: Path, split: str) -> pl.DataFrame:
    name = "test_unlabeled" if split == "test" else split
    return pl.read_parquet(data_dir / f"{name}.parquet")


def to_arrays(df: pl.DataFrame):
    hist = df["hist_seq"].to_numpy()
    hist_ts = df["hist_seq_ts"].to_numpy()
    if getattr(hist, "dtype", None) == object:
        hist = np.stack(hist).astype(np.int32)
    else:
        hist = np.asarray(hist, dtype=np.int32)
    if getattr(hist_ts, "dtype", None) == object:
        hist_ts = np.stack(hist_ts).astype(np.int64)
    else:
        hist_ts = np.asarray(hist_ts, dtype=np.int64)
    # pad/truncate to HIST_LEN, keep last columns (most recent)
    if hist.shape[1] > HIST_LEN:
        hist = hist[:, -HIST_LEN:]
        hist_ts = hist_ts[:, -HIST_LEN:]
    elif hist.shape[1] < HIST_LEN:
        pad = HIST_LEN - hist.shape[1]
        hist = np.pad(hist, ((0, 0), (pad, 0)))
        hist_ts = np.pad(hist_ts, ((0, 0), (pad, 0)))
    return {
        "user": df["user_id"].to_numpy().astype(np.int64),
        "item": df["item_id"].to_numpy().astype(np.int64),
        "likes": df["likes_level"].to_numpy().astype(np.float64),
        "views": df["views_level"].to_numpy().astype(np.float64),
        "ts": df["timestamp"].to_numpy().astype(np.int64),
        "hist": hist,
        "hist_ts": hist_ts,
        "label": (
            df["label"].to_numpy().astype(np.int32)
            if "label" in df.columns and df["label"].null_count() == 0
            else None
        ),
    }


def build_stats(train: dict):
    item = train["item"]
    max_item = int(item.max())
    counts = np.bincount(item, minlength=max_item + 1).astype(np.float64)
    likes_sum = np.bincount(item, weights=train["likes"], minlength=max_item + 1)
    views_sum = np.bincount(item, weights=train["views"], minlength=max_item + 1)
    item_freq = np.log1p(counts)
    item_likes = likes_sum / np.maximum(counts, 1)
    item_views = views_sum / np.maximum(counts, 1)
    user_counts = np.bincount(train["user"], minlength=MAX_USER + 1).astype(np.float64)
    user_freq = np.log1p(user_counts)
    return item_freq, item_likes, item_views, user_freq, max_item


def build_matrix(a: dict, item_freq, item_likes, item_views, user_freq, max_item):
    n = len(a["user"])
    item = a["item"]
    user = a["user"]
    ts = a["ts"]
    hist, hist_ts = a["hist"], a["hist_ts"]

    m = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    m[:, 0] = user
    m[:, 1] = item
    m[:, 2] = a["likes"]
    m[:, 3] = a["views"]
    m[:, 4] = ((ts // 3_600_000) % 24)
    m[:, 5] = ((ts // 86_400_000) % 7)

    hist_len = np.empty(n, dtype=np.float32)
    last_item = np.empty(n, dtype=np.float32)
    last_hist_ts = np.empty(n, dtype=np.float64)
    item_in_hist = np.zeros(n, dtype=np.float32)
    chunk = 400_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        block = hist[s:e]
        hist_len[s:e] = (block != 0).sum(axis=1)
        last_item[s:e] = block[:, -1]
        item_in_hist[s:e] = (block == item[s:e, None]).any(axis=1)
        last_hist_ts[s:e] = hist_ts[s:e][:, -1]
    m[:, 6] = hist_len
    m[:, 7] = last_item
    m[:, 8] = item_freq[np.clip(item, 0, max_item)]
    m[:, 9] = user_freq[np.clip(user, 0, MAX_USER)]
    m[:, 10] = item_in_hist
    m[:, 11] = np.log1p(np.maximum(ts - last_hist_ts, 0))
    li = np.clip(last_item.astype(np.int64), 0, max_item)
    m[:, 12] = item_likes[li]
    m[:, 13] = item_views[li]
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--target_rounds", type=int, default=3500)
    parser.add_argument("--chunk", type=int, default=250)
    args, _ = parser.parse_known_args()

    t0 = time.time()
    data_dir = find_data_dir()
    print("data_dir:", data_dir, flush=True)

    print("loading train...", flush=True)
    train = to_arrays(load_frame(data_dir, "train"))
    print("train rows:", len(train["user"]), f"{time.time() - t0:.0f}s", flush=True)
    valid = to_arrays(load_frame(data_dir, "valid"))
    test = to_arrays(load_frame(data_dir, "test"))
    print("valid/test loaded", f"{time.time() - t0:.0f}s", flush=True)

    item_freq, item_likes, item_views, user_freq, max_item = build_stats(train)
    print("stats done", f"{time.time() - t0:.0f}s", flush=True)

    x_train = build_matrix(train, item_freq, item_likes, item_views, user_freq, max_item)
    x_valid = build_matrix(valid, item_freq, item_likes, item_views, user_freq, max_item)
    x_test = build_matrix(test, item_freq, item_likes, item_views, user_freq, max_item)
    print("matrices done", x_train.shape, f"{time.time() - t0:.0f}s", flush=True)

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": 0,
    }
    dtrain = lgb.Dataset(
        x_train, label=train["label"], feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_IDX, free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        x_valid, label=valid["label"], feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_IDX, reference=dtrain, free_raw_data=False,
    )

    booster = None
    if args.resume and MODEL_PATH.exists():
        booster = lgb.Booster(model_file=str(MODEL_PATH))
        print("resuming from", booster.num_trees(), "trees", flush=True)
    elif MODEL_PATH.exists():
        booster = lgb.Booster(model_file=str(MODEL_PATH))
        print("loaded existing model", booster.num_trees(), "trees", flush=True)

    while booster is None or booster.num_trees() < args.target_rounds:
        booster = lgb.train(
            params, dtrain, num_boost_round=args.chunk,
            init_model=booster, valid_sets=[dvalid],
            callbacks=[lgb.log_evaluation(100)],
        )
        booster.save_model(str(MODEL_PATH))
        print(
            f"checkpoint round={booster.num_trees()} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        if booster.num_trees() >= args.target_rounds:
            break

    valid_pred = booster.predict(x_valid)
    np.save(WORK / "lgbm_valid_probabilities.npy", valid_pred)
    test_pred = np.nan_to_num(booster.predict(x_test), nan=0.5)
    np.save(WORK / "lgbm_test_probabilities.npy", test_pred)

    import json
    from sklearn.metrics import log_loss, roc_auc_score
    print("valid metrics", json.dumps({
        "auc": float(roc_auc_score(valid["label"], valid_pred)),
        "logloss": float(log_loss(valid["label"], valid_pred, labels=[0, 1])),
    }), flush=True)
    print("saved predictions to", WORK, flush=True)

    import csv
    import zipfile
    csv_path = WORK / "prediction.csv"
    zip_path = WORK / "prediction.zip"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("ID", "Task1&2"))
        writer.writerows(
            (i, f"{float(p):.10f}") for i, p in enumerate(test_pred)
        )
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, arcname="prediction.csv")
    print("submission written:", zip_path, flush=True)


if __name__ == "__main__":
    main()
