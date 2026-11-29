import json
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
CACHE = OUT / "cache"
SUBMISSIONS = OUT / "submissions"

# columns:
# 0 user, 1 item, 2 likes, 3 views, 4 ts_hour, 5 ts_dow, 6 hist_len,
# 7 last_item, 8 item_freq, 9 user_freq, 10 item_in_hist, 11 recency_log,
# 12 last_item_likes, 13 last_item_views
FEATURE_NAMES = [
    "user", "item", "likes", "views", "ts_hour", "ts_dow", "hist_len",
    "last_item", "item_freq", "user_freq", "item_in_hist", "recency_log",
    "last_item_likes", "last_item_views",
]
CATEGORICAL_IDX = [0, 1, 7]

MAX_USER = 1_000_000


def load_split_arrays(split: str):
    prefix = "test" if split == "test_unlabeled" else split
    arrays = {
        name: np.load(CACHE / f"{prefix}_{name}.npy", mmap_mode="r")
        for name in ("user", "item", "likes", "views", "timestamp", "hist_seq", "hist_ts")
    }
    return arrays


def build_item_stats():
    train = load_split_arrays("train")
    item = np.asarray(train["item"], dtype=np.int64)
    likes = np.asarray(train["likes"], dtype=np.float64)
    views = np.asarray(train["views"], dtype=np.float64)
    max_item = int(item.max())
    counts = np.bincount(item, minlength=max_item + 1).astype(np.float64)
    likes_sum = np.bincount(item, weights=likes, minlength=max_item + 1)
    views_sum = np.bincount(item, weights=views, minlength=max_item + 1)
    item_freq = np.log1p(counts)
    item_likes = likes_sum / np.maximum(counts, 1)
    item_views = views_sum / np.maximum(counts, 1)
    return item_freq, item_likes, item_views, max_item


def build_user_freq():
    train = load_split_arrays("train")
    user = np.asarray(train["user"], dtype=np.int64)
    counts = np.bincount(user, minlength=MAX_USER + 1).astype(np.float64)
    return np.log1p(counts)


def build_matrix(split: str, item_freq, item_likes, item_views, user_freq, max_item):
    a = load_split_arrays(split)
    n = len(a["user"])
    item = np.asarray(a["item"], dtype=np.int64)
    user = np.asarray(a["user"], dtype=np.int64)
    ts = np.asarray(a["timestamp"], dtype=np.int64)
    hist = a["hist_seq"]
    hist_ts = a["hist_ts"]

    matrix = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    matrix[:, 0] = user
    matrix[:, 1] = item
    matrix[:, 2] = np.asarray(a["likes"], dtype=np.float32)
    matrix[:, 3] = np.asarray(a["views"], dtype=np.float32)
    matrix[:, 4] = ((ts // 3_600_000) % 24).astype(np.float32)
    matrix[:, 5] = ((ts // 86_400_000) % 7).astype(np.float32)

    hist_len = np.empty(n, dtype=np.float32)
    last_item = np.empty(n, dtype=np.float32)
    last_hist_ts = np.empty(n, dtype=np.float64)
    item_in_hist = np.zeros(n, dtype=np.float32)
    chunk = 400_000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = np.asarray(hist[start:end])
        hist_len[start:end] = (block != 0).sum(axis=1)
        last_item[start:end] = block[:, -1]
        item_in_hist[start:end] = (block == item[start:end, None]).any(axis=1)
        last_hist_ts[start:end] = np.asarray(hist_ts[start:end])[:, -1]
    matrix[:, 6] = hist_len
    matrix[:, 7] = last_item
    matrix[:, 8] = item_freq[np.clip(item, 0, max_item)]
    matrix[:, 9] = user_freq[np.clip(user, 0, MAX_USER)]
    matrix[:, 10] = item_in_hist
    matrix[:, 11] = np.log1p(np.maximum(ts - last_hist_ts, 0)).astype(np.float32)
    li = np.clip(last_item.astype(np.int64), 0, max_item)
    matrix[:, 12] = item_likes[li]
    matrix[:, 13] = item_views[li]
    return matrix


def load_label(split: str):
    path = CACHE / f"{split}_label.npy"
    if path.exists():
        return np.asarray(np.load(path, mmap_mode="r"), dtype=np.int32)
    return None


def main():
    t0 = time.time()
    print("building item/user stats...", flush=True)
    item_freq, item_likes, item_views, max_item = build_item_stats()
    user_freq = build_user_freq()
    print(f"stats done {time.time() - t0:.0f}s max_item={max_item}", flush=True)

    print("building train matrix...", flush=True)
    x_train = build_matrix("train", item_freq, item_likes, item_views, user_freq, max_item)
    y_train = load_label("train")
    print("train", x_train.shape, f"{time.time() - t0:.0f}s", flush=True)
    x_valid = build_matrix("valid", item_freq, item_likes, item_views, user_freq, max_item)
    y_valid = load_label("valid")
    print("valid", x_valid.shape, f"{time.time() - t0:.0f}s", flush=True)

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
        x_train, label=y_train, feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_IDX, free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        x_valid, label=y_valid, feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_IDX, reference=dtrain, free_raw_data=False,
    )
    model_path = OUT / "lgbm_v2_model.txt"
    booster = None
    total_rounds = 3500
    chunk = 500
    for start_round in range(0, total_rounds, chunk):
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=chunk,
            init_model=booster,
            valid_sets=[dvalid],
            callbacks=[lgb.log_evaluation(100)],
        )
        booster.save_model(str(model_path))
        print(
            f"checkpoint saved at round {booster.num_trees()} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    model = booster
    print("best_iteration", model.num_trees(), f"{time.time() - t0:.0f}s", flush=True)
    model.save_model(str(model_path))
    print("model saved", flush=True)

    valid_pred = model.predict(x_valid)
    from sklearn.metrics import log_loss, roc_auc_score

    metrics = {
        "auc": float(roc_auc_score(y_valid, valid_pred)),
        "logloss": float(log_loss(y_valid, valid_pred, labels=[0, 1])),
    }
    print("lgbm_v2 valid", json.dumps(metrics))
    np.save(OUT / "lgbm_v2_valid_probabilities.npy", valid_pred)

    print("building test matrix...", flush=True)
    x_test = build_matrix("test_unlabeled", item_freq, item_likes, item_views, user_freq, max_item)
    test_pred = np.nan_to_num(
        model.predict(x_test), nan=0.5
    )
    np.save(SUBMISSIONS / "lgbm_v2_test_probabilities.npy", test_pred)
    print("saved lgbm_v2 test probs", len(test_pred), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
