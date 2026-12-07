import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fe_tabular import add_static_domain_features
from utils_log import get_logger

LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"
SUB_DIR = BASE_DIR / "submissions"


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h > 0 else (f"{m}m{s:02d}s" if m > 0 else f"{s}s")


class CatBoostLogStream:
    def __init__(self, logger, prefix: str):
        self.logger, self.prefix, self._buf = logger, prefix, ""

    def write(self, msg: str):
        self._buf += str(msg)
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self.logger.info(f"  [{self.prefix}] {line.strip()}")

    def flush(self):
        if self._buf.strip():
            self.logger.info(f"  [{self.prefix}] {self._buf.strip()}")
            self._buf = ""


def build_catboost_df(num_df, raw_df, raw_cat_cols, text_cols):
    keep_num = [c for c in num_df.columns if not c.startswith("cat_id_")]
    return pd.concat(
        [
            num_df[keep_num].reset_index(drop=True),
            raw_df[raw_cat_cols].fillna("__missing__").astype(str).reset_index(drop=True),
            raw_df[text_cols].fillna("").astype(str).reset_index(drop=True),
        ],
        axis=1,
    )


def main():
    logger = get_logger("tune_catboost", log_dir=LOGS_DIR, log_filename="16_tune_catboost.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        fold_data = pickle.load(f)["fold_data"]

    train_ext = add_static_domain_features(train_clean)
    test_ext = add_static_domain_features(test_clean)
    train_ext["desc_short"] = train_ext["desc_clean"].fillna("").astype(str).str[:500]
    test_ext["desc_short"] = test_ext["desc_clean"].fillna("").astype(str).str[:500]

    raw_cat_cols = ["cat_1", "cat_2", "cat_3", "cat_4", "cat_5", "cat_leaf", "brand_clean", "name_first_word", "name_first_2words"]
    raw_cat_cols += [c for c in train_ext.columns if c.startswith("spec_")]
    text_cols = ["name_clean", "category_clean", "specs_text", "desc_short"]

    logger.info("========== CatBoost v2 充分收敛训练 (iterations=4500, lr=0.06) ==========")
    oof_cat = np.zeros(len(train_clean), dtype=np.float64)
    test_cat = np.zeros(len(test_clean), dtype=np.float64)
    t0 = time.time()

    for fold, (tr_idx, va_idx, X_tr_num, X_va_num, X_te_num) in enumerate(fold_data):
        fold_cache = OUTPUTS_DIR / f"cat_v2_fold_{fold}.npz"
        if fold_cache.exists():
            d = np.load(fold_cache)
            oof_cat[va_idx] = np.expm1(d["va_log"])
            test_cat += np.expm1(d["te_log"]) / 5.0
            logger.info(f"  Fold {fold} 缓存已存在，跳过。")
            continue

        tr_pool = Pool(build_catboost_df(X_tr_num, train_ext.iloc[tr_idx], raw_cat_cols, text_cols), y_log[tr_idx], cat_features=raw_cat_cols, text_features=text_cols)
        va_pool = Pool(build_catboost_df(X_va_num, train_ext.iloc[va_idx], raw_cat_cols, text_cols), y_log[va_idx], cat_features=raw_cat_cols, text_features=text_cols)
        te_pool = Pool(build_catboost_df(X_te_num, test_ext, raw_cat_cols, text_cols), cat_features=raw_cat_cols, text_features=text_cols)

        cb = CatBoostRegressor(
            iterations=4500,
            depth=6,
            l2_leaf_reg=3.0,
            learning_rate=0.06,
            loss_function="RMSE",
            eval_metric="RMSE",
            task_type="CPU",
            thread_count=-1,
            random_seed=42 + fold,
            early_stopping_rounds=200,
            use_best_model=True,
        )
        cb_stream = CatBoostLogStream(logger, f"CatBoost-v2 Fold {fold}")
        cb.fit(tr_pool, eval_set=va_pool, verbose=500, log_cout=cb_stream)
        cb_stream.flush()

        va_log = np.clip(cb.predict(va_pool), 0.0, 14.0)
        te_log = np.clip(cb.predict(te_pool), 0.0, 14.0)
        np.savez(fold_cache, va_log=va_log, te_log=te_log)

        oof_cat[va_idx] = np.expm1(va_log)
        test_cat += np.expm1(te_log) / 5.0
        elapsed = time.time() - t0
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  --> [CatBoost-v2 {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"BestIter={cb.get_best_iteration():4d} | Val Log-RMSE={rmse(y_log[va_idx], va_log):.5f} | Val Raw-RMSE={rmse(y_raw[va_idx], oof_cat[va_idx]):.2f}"
        )

    logger.info(
        f"========== CatBoost v2 汇总 (旧版 Log-RMSE=0.41981): "
        f"Log-RMSE={rmse(y_log, np.log1p(oof_cat)):.5f} | Raw-All={rmse(y_raw, oof_cat):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], oof_cat[mask_no_f0]):.2f} =========="
    )
    np.save(OUTPUTS_DIR / "oof_cat_v2.npy", oof_cat)
    np.save(OUTPUTS_DIR / "test_cat_v2.npy", test_cat)
    sub_path = SUB_DIR / "sub_17_catboost_v2.csv"
    pd.DataFrame({"id": test_clean["id"].values, "price": test_cat}).to_csv(sub_path, index=False)
    logger.info(f"已保存提交文件: {sub_path} | 预测范围: {test_cat.min():.2f} ~ {test_cat.max():.2f}")


if __name__ == "__main__":
    main()