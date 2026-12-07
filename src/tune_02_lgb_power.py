import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils_log import get_logger

LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"
SUB_DIR = BASE_DIR / "submissions"


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    return f"{m}m{s:02d}s" if m > 0 else f"{s}s"


def main():
    logger = get_logger("tune_lgb_power", log_dir=LOGS_DIR, log_filename="14_tune_lgb_power.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    fold_data = cache["fold_data"]
    all_cat_cols = cache["all_cat_cols"]

    powers = [0.20, 0.25, 0.30, 0.35, 0.40]
    params = {
        "n_estimators": 2500,
        "learning_rate": 0.025,
        "num_leaves": 95,
        "max_depth": 11,
        "min_child_samples": 25,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.60,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
    }

    logger.info("========== LightGBM 幂次变换 (y^p) 调参搜索 ==========")
    best_p, best_raw = None, 1e18
    best_oof, best_test = None, None
    t0 = time.time()

    for idx, p in enumerate(powers, 1):
        y_pow = np.power(y_raw, p)
        oof_p = np.zeros(len(y_raw), dtype=np.float64)
        test_p = np.zeros(len(test_clean), dtype=np.float64)

        for fold, (tr_idx, va_idx, X_tr, X_va, X_te) in enumerate(fold_data):
            cat_cols = [c for c in X_tr.columns if c in all_cat_cols]
            model = lgb.LGBMRegressor(**params, random_state=100 + fold, n_jobs=-1, verbose=-1)
            model.fit(
                X_tr, y_pow[tr_idx],
                eval_X=(X_tr, X_va),
                eval_y=(y_pow[tr_idx], y_pow[va_idx]),
                eval_names=["train", "valid"],
                eval_metric="rmse",
                categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            va_pred = np.clip(model.predict(X_va), 1.0, None)
            te_pred = np.clip(model.predict(X_te), 1.0, None)
            oof_p[va_idx] = np.clip(np.power(va_pred, 1.0 / p), 10.0, 600000.0)
            test_p += np.clip(np.power(te_pred, 1.0 / p), 10.0, 600000.0) / 5.0

        s_all = rmse(y_raw, oof_p)
        s_f14 = rmse(y_raw[mask_no_f0], oof_p[mask_no_f0])
        s_log = rmse(y_log, np.log1p(oof_p))
        elapsed = time.time() - t0
        eta = elapsed / idx * (len(powers) - idx)
        logger.info(
            f"  [进度 {idx}/{len(powers)} ({idx/len(powers)*100:5.1f}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"power={p:.2f} -> Log-RMSE={s_log:.5f} | Raw-All={s_all:.2f} | Raw-Fold1~4={s_f14:.2f} | MaxPred={oof_p.max():,.1f}"
        )
        if s_all < best_raw:
            best_raw = s_all
            best_p = p
            best_oof = oof_p.copy()
            best_test = test_p.copy()

    logger.info(f"========== LightGBM-Power v2 汇总 (旧版 p=0.30 Raw-All=5403.09) ==========")
    logger.info(f"最优 power={best_p} | Raw-All={best_raw:.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], best_oof[mask_no_f0]):.2f}")

    np.save(OUTPUTS_DIR / "oof_lgb_pow_v2.npy", best_oof)
    np.save(OUTPUTS_DIR / "test_lgb_pow_v2.npy", best_test)
    sub_path = SUB_DIR / "sub_15_lgb_power_v2.csv"
    pd.DataFrame({"id": test_clean["id"].values, "price": best_test}).to_csv(sub_path, index=False)
    logger.info(f"已保存提交文件: {sub_path} | 预测范围: {best_test.min():.2f} ~ {best_test.max():.2f}")


if __name__ == "__main__":
    main()