import json
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb

from phase6_lgbm_v2 import (
    CACHE,
    OUT,
    SUBMISSIONS,
    build_item_stats,
    build_matrix,
    build_user_freq,
    load_label,
)


def main():
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "lgbm_v2_model.txt"
    t0 = time.time()
    model = lgb.Booster(model_file=str(model_path))
    print("loaded", model_path, "trees:", model.num_trees())

    item_freq, item_likes, item_views, max_item = build_item_stats()
    user_freq = build_user_freq()

    x_valid = build_matrix("valid", item_freq, item_likes, item_views, user_freq, max_item)
    y_valid = load_label("valid")
    valid_pred = model.predict(x_valid)
    np.save(OUT / "lgbm_v2_valid_probabilities.npy", valid_pred)

    from sklearn.metrics import log_loss, roc_auc_score

    print("lgbm_v2 valid", json.dumps({
        "auc": float(roc_auc_score(y_valid, valid_pred)),
        "logloss": float(log_loss(y_valid, valid_pred, labels=[0, 1])),
    }), f"{time.time() - t0:.0f}s")

    x_test = build_matrix("test_unlabeled", item_freq, item_likes, item_views, user_freq, max_item)
    test_pred = np.nan_to_num(model.predict(x_test), nan=0.5)
    np.save(SUBMISSIONS / "lgbm_v2_test_probabilities.npy", test_pred)
    print("saved lgbm_v2 test probs", len(test_pred), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
