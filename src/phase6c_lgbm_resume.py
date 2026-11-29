import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb

from phase6_lgbm_v2 import (
    CACHE,
    FEATURE_NAMES,
    CATEGORICAL_IDX,
    OUT,
    SUBMISSIONS,
    build_item_stats,
    build_matrix,
    build_user_freq,
    load_label,
)


def main():
    target_rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3500
    model_path = OUT / "lgbm_v2_model.txt"
    t0 = time.time()

    item_freq, item_likes, item_views, max_item = build_item_stats()
    user_freq = build_user_freq()
    x_train = build_matrix("train", item_freq, item_likes, item_views, user_freq, max_item)
    y_train = load_label("train")
    x_valid = build_matrix("valid", item_freq, item_likes, item_views, user_freq, max_item)
    y_valid = load_label("valid")
    print(f"matrices ready {time.time() - t0:.0f}s", flush=True)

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

    booster = lgb.Booster(model_file=str(model_path))
    print("resuming from", booster.num_trees(), "trees", flush=True)

    while booster.num_trees() < target_rounds:
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=250,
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

    booster.save_model(str(model_path))
    valid_pred = booster.predict(x_valid)
    np.save(OUT / "lgbm_v2_valid_probabilities.npy", valid_pred)
    x_test = build_matrix("test_unlabeled", item_freq, item_likes, item_views, user_freq, max_item)
    test_pred = np.nan_to_num(booster.predict(x_test), nan=0.5)
    np.save(SUBMISSIONS / "lgbm_v2_test_probabilities.npy", test_pred)
    print("done", booster.num_trees(), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
