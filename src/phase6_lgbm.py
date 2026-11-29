import json
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
CACHE = OUT / "cache"
SUBMISSIONS = OUT / "submissions"

# columns: user, item, likes, views, ts_hour, ts_dow, hist_len, last_item
FEATURE_NAMES = [
    "user", "item", "likes", "views", "ts_hour", "ts_dow", "hist_len", "last_item",
]
CATEGORICAL_IDX = [0, 1, 7]


def build_matrix(split: str):
    prefix = "test" if split == "test_unlabeled" else split
    user = np.load(CACHE / f"{prefix}_user.npy", mmap_mode="r")
    item = np.load(CACHE / f"{prefix}_item.npy", mmap_mode="r")
    likes = np.load(CACHE / f"{prefix}_likes.npy", mmap_mode="r")
    views = np.load(CACHE / f"{prefix}_views.npy", mmap_mode="r")
    ts = np.load(CACHE / f"{prefix}_timestamp.npy", mmap_mode="r")
    hist = np.load(CACHE / f"{prefix}_hist_seq.npy", mmap_mode="r")
    n = len(user)

    matrix = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    matrix[:, 0] = np.asarray(user, dtype=np.float32)
    matrix[:, 1] = np.asarray(item, dtype=np.float32)
    matrix[:, 2] = np.asarray(likes, dtype=np.float32)
    matrix[:, 3] = np.asarray(views, dtype=np.float32)
    ts_arr = np.asarray(ts)
    matrix[:, 4] = ((ts_arr // 3_600_000) % 24).astype(np.float32)
    matrix[:, 5] = ((ts_arr // 86_400_000) % 7).astype(np.float32)
    matrix[:, 7] = np.asarray(hist[:, -1], dtype=np.float32)

    hist_len = np.empty(n, dtype=np.float32)
    chunk = 500_000
    for start in range(0, n, chunk):
        block = np.asarray(hist[start : start + chunk])
        hist_len[start : start + chunk] = (block != 0).sum(axis=1)
    matrix[:, 6] = hist_len
    return matrix


def load_label(split: str):
    label_path = CACHE / f"{split}_label.npy"
    if label_path.exists():
        return np.asarray(np.load(label_path, mmap_mode="r"), dtype=np.int32)
    return None


def main():
    t0 = time.time()
    print("building train matrix...", flush=True)
    x_train = build_matrix("train")
    y_train = load_label("train")
    print("train", x_train.shape, f"{time.time() - t0:.0f}s", flush=True)
    x_valid = build_matrix("valid")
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
        x_train,
        label=y_train,
        feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_IDX,
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        x_valid,
        label=y_valid,
        feature_name=FEATURE_NAMES,
        categorical_feature=CATEGORICAL_IDX,
        reference=dtrain,
        free_raw_data=False,
    )
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(100)],
    )
    print("best_iteration", model.best_iteration, f"{time.time() - t0:.0f}s")

    valid_pred = model.predict(
        x_valid, num_iteration=model.best_iteration
    )
    from sklearn.metrics import log_loss, roc_auc_score

    metrics = {
        "auc": float(roc_auc_score(y_valid, valid_pred)),
        "logloss": float(log_loss(y_valid, valid_pred, labels=[0, 1])),
    }
    print("lgbm valid", json.dumps(metrics))
    np.save(OUT / "lgbm_valid_probabilities.npy", valid_pred)

    print("building test matrix...", flush=True)
    x_test = build_matrix("test_unlabeled")
    test_pred = model.predict(x_test, num_iteration=model.best_iteration)
    test_pred = np.nan_to_num(test_pred, nan=0.5)
    np.save(SUBMISSIONS / "lgbm_test_probabilities.npy", test_pred)
    print("saved lgbm test probs", len(test_pred), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
