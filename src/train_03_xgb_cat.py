import pickle
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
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

optuna.logging.set_verbosity(optuna.logging.WARNING)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class XgbLoggerCallback(xgb.callback.TrainingCallback):
    def __init__(self, logger, fold: int, period: int = 200):
        super().__init__()
        self.logger = logger
        self.fold = fold
        self.period = period

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        if epoch == 0 or (epoch + 1) % self.period == 0:
            tr_rmse = evals_log["validation_0"]["rmse"][-1]
            va_rmse = evals_log["validation_1"]["rmse"][-1]
            self.logger.info(
                f"  [XGB Fold {self.fold}] Iter {epoch + 1:4d} | "
                f"Train-RMSE(log): {tr_rmse:.5f} | Val-RMSE(log): {va_rmse:.5f}"
            )
        return False


class CatBoostLogStream:
    """将 CatBoost 训练过程中的 verbose 指标与剩余时间转发至带时间戳日志"""
    def __init__(self, logger, prefix: str):
        self.logger = logger
        self.prefix = prefix
        self._buf = ""

    def write(self, msg: str):
        self._buf += str(msg)
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if line:
                self.logger.info(f"  [{self.prefix}] {line}")

    def flush(self):
        if self._buf.strip():
            self.logger.info(f"  [{self.prefix}] {self._buf.strip()}")
            self._buf = ""


def build_catboost_df(num_df: pd.DataFrame, raw_df: pd.DataFrame, raw_cat_cols: list[str], text_cols: list[str]) -> pd.DataFrame:
    keep_num_cols = [c for c in num_df.columns if not c.startswith("cat_id_")]
    part_num = num_df[keep_num_cols].reset_index(drop=True)
    part_cat = raw_df[raw_cat_cols].fillna("__missing__").astype(str).reset_index(drop=True)
    part_txt = raw_df[text_cols].fillna("").astype(str).reset_index(drop=True)
    return pd.concat([part_num, part_cat, part_txt], axis=1)


def main():
    logger = get_logger("xgb_cat", log_dir=LOGS_DIR, log_filename="06_xgb_cat.log")

    logger.info("========== 1. 加载数据与 5-Fold 特征缓存 ==========")
    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    fold_data = cache["fold_data"]
    logger.info(f"缓存加载完成 -> 共 {len(fold_data)} 折，特征维度={fold_data[0][2].shape}")

    # ---------------------------------------------------------
    # Part A: XGBoost (CPU 16线程 hist) 快速 Optuna 调参 + 5 折训练
    # ---------------------------------------------------------
    logger.info("========== 2. XGBoost Optuna 自动调参 (8 Trials x 2 Folds = 16步) ==========")
    n_trials = 8
    tune_folds = [0, 1]
    total_tune_steps = n_trials * len(tune_folds)
    tune_step = 0
    optuna_t0 = time.time()

    def xgb_objective(trial):
        nonlocal tune_step
        params = {
            "n_estimators": 1800,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 5, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 25.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.70, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 20.0, log=True),
        }

        fold_log_scores = []
        for f_idx in tune_folds:
            tr_idx, va_idx, X_tr, X_va, _ = fold_data[f_idx]
            model = xgb.XGBRegressor(
                **params,
                tree_method="hist",
                device="cpu",
                n_jobs=-1,
                eval_metric="rmse",
                early_stopping_rounds=80,
                random_state=42 + f_idx,
            )
            model.fit(
                X_tr, y_log[tr_idx],
                eval_set=[(X_va, y_log[va_idx])],
                verbose=False,
            )
            va_log = np.clip(model.predict(X_va), 0.0, 14.0)
            f_score = rmse(y_log[va_idx], va_log)
            fold_log_scores.append(f_score)

            tune_step += 1
            elapsed = time.time() - optuna_t0
            eta = elapsed / tune_step * (total_tune_steps - tune_step)
            logger.info(
                f"  [XGB调参 {tune_step:2d}/{total_tune_steps} ({tune_step/total_tune_steps*100:5.1f}%) | "
                f"已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
                f"Trial {trial.number} Fold {f_idx} -> BestIter={model.best_iteration:4d}, Log-RMSE={f_score:.5f}"
            )

        mean_log_s = float(np.mean(fold_log_scores))
        logger.info(
            f"  --> [Trial {trial.number} 小结] 2折平均 Log-RMSE={mean_log_s:.5f} | "
            f"lr={params['learning_rate']:.4f}, depth={params['max_depth']}, mcw={params['min_child_weight']:.1f}"
        )
        return mean_log_s

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(xgb_objective, n_trials=n_trials)

    best_xgb_params = study.best_params.copy()
    best_xgb_params["n_estimators"] = 3000
    logger.info(f"XGBoost 最优参数: {best_xgb_params}")

    logger.info("========== 3. 最优 XGBoost 5-Fold 最终训练 ==========")
    oof_xgb = np.zeros(len(train_clean), dtype=np.float64)
    test_xgb = np.zeros(len(test_clean), dtype=np.float64)
    xgb_iters = []
    xgb_t0 = time.time()

    for fold, (tr_idx, va_idx, X_tr, X_va, X_te) in enumerate(fold_data):
        model = xgb.XGBRegressor(
            **best_xgb_params,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            eval_metric="rmse",
            early_stopping_rounds=100,
            random_state=42 + fold,
            callbacks=[XgbLoggerCallback(logger, fold, period=200)],
        )
        model.fit(
            X_tr, y_log[tr_idx],
            eval_set=[(X_tr, y_log[tr_idx]), (X_va, y_log[va_idx])],
            verbose=False,
        )
        va_log = np.clip(model.predict(X_va), 0.0, 14.0)
        te_log = np.clip(model.predict(X_te), 0.0, 14.0)
        oof_xgb[va_idx] = np.expm1(va_log)
        test_xgb += np.expm1(te_log) / 5.0
        xgb_iters.append(int(model.best_iteration))

        elapsed = time.time() - xgb_t0
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  --> [XGB最终训练 {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"BestIter={model.best_iteration:4d} | Val Log-RMSE={rmse(y_log[va_idx], va_log):.5f} | "
            f"Val Raw-RMSE={rmse(y_raw[va_idx], oof_xgb[va_idx]):.4f}"
        )

    xgb_raw_rmse = rmse(y_raw, oof_xgb)
    xgb_log_rmse = rmse(y_log, np.log1p(np.clip(oof_xgb, 0, None)))
    logger.info(f"[XGBoost 汇总] 5-Fold Log-RMSE={xgb_log_rmse:.5f} | Raw-RMSE={xgb_raw_rmse:.4f} | 最佳树数={xgb_iters}")

    np.save(OUTPUTS_DIR / "oof_xgb.npy", oof_xgb)
    np.save(OUTPUTS_DIR / "test_xgb.npy", test_xgb)
    sub_xgb = pd.DataFrame({"id": test_clean["id"].values, "price": test_xgb})
    sub_xgb.to_csv(SUB_DIR / "sub_03_xgb.csv", index=False)
    logger.info(f"已保存 XGBoost 提交文件: {SUB_DIR / 'sub_03_xgb.csv'}")

    # ---------------------------------------------------------
    # Part B: CatBoost (原生 cat_features + 未压缩 text_features)
    # ---------------------------------------------------------
    logger.info("========== 4. 准备 CatBoost 原生类别与文本特征 ==========")
    train_ext = add_static_domain_features(train_clean)
    test_ext = add_static_domain_features(test_clean)
    train_ext["desc_short"] = train_ext["desc_clean"].fillna("").astype(str).str[:500]
    test_ext["desc_short"] = test_ext["desc_clean"].fillna("").astype(str).str[:500]

    raw_cat_cols = ["cat_1", "cat_2", "cat_3", "cat_4", "cat_5", "cat_leaf", "brand_clean", "name_first_word", "name_first_2words"]
    raw_cat_cols += [c for c in train_ext.columns if c.startswith("spec_")]
    text_cols = ["name_clean", "category_clean", "specs_text", "desc_short"]
    logger.info(f"CatBoost 原生类别列数: {len(raw_cat_cols)}, 原生文本列: {text_cols}")

    logger.info("========== 5. CatBoost 超参数对比实验 (3组配置 x 2 Folds = 6步) ==========")
    cb_configs = [
        {"depth": 6, "l2_leaf_reg": 3.0, "learning_rate": 0.05},
        {"depth": 7, "l2_leaf_reg": 5.0, "learning_rate": 0.04},
        {"depth": 7, "l2_leaf_reg": 10.0, "learning_rate": 0.04},
    ]
    best_cb_cfg = cb_configs[0]
    best_cb_tune_score = 1e18
    cb_total_steps = len(cb_configs) * 2
    cb_step = 0
    cb_tune_t0 = time.time()

    for idx_cfg, cfg in enumerate(cb_configs):
        val_scores = []
        for f_idx in [0, 1]:
            tr_idx, va_idx, X_tr_num, X_va_num, _ = fold_data[f_idx]
            X_tr_cb = build_catboost_df(X_tr_num, train_ext.iloc[tr_idx], raw_cat_cols, text_cols)
            X_va_cb = build_catboost_df(X_va_num, train_ext.iloc[va_idx], raw_cat_cols, text_cols)

            tr_pool = Pool(X_tr_cb, y_log[tr_idx], cat_features=raw_cat_cols, text_features=text_cols)
            va_pool = Pool(X_va_cb, y_log[va_idx], cat_features=raw_cat_cols, text_features=text_cols)

            cb = CatBoostRegressor(
                iterations=1800,
                depth=cfg["depth"],
                l2_leaf_reg=cfg["l2_leaf_reg"],
                learning_rate=cfg["learning_rate"],
                loss_function="RMSE",
                eval_metric="RMSE",
                task_type="CPU",
                thread_count=-1,
                random_seed=42 + f_idx,
                early_stopping_rounds=100,
                use_best_model=True,
            )
            cb.fit(tr_pool, eval_set=va_pool, verbose=False)
            pred_va_log = np.clip(cb.predict(va_pool), 0.0, 14.0)
            f_s = rmse(y_log[va_idx], pred_va_log)
            val_scores.append(f_s)

            cb_step += 1
            elapsed = time.time() - cb_tune_t0
            eta = elapsed / cb_step * (cb_total_steps - cb_step)
            logger.info(
                f"  [CatBoost调参 {cb_step}/{cb_total_steps} ({cb_step/cb_total_steps*100:5.1f}%) | "
                f"已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
                f"配置{idx_cfg} Fold {f_idx} -> BestIter={cb.get_best_iteration():4d}, Log-RMSE={f_s:.5f}"
            )

        mean_score = float(np.mean(val_scores))
        logger.info(f"  --> 配置 {cfg} 2折平均 Log-RMSE={mean_score:.5f}")
        if mean_score < best_cb_tune_score:
            best_cb_tune_score = mean_score
            best_cb_cfg = cfg

    logger.info(f"CatBoost 选定最优配置: {best_cb_cfg}")

    logger.info("========== 6. 最优 CatBoost 5-Fold 最终训练 ==========")
    oof_cat = np.zeros(len(train_clean), dtype=np.float64)
    test_cat = np.zeros(len(test_clean), dtype=np.float64)
    cb_iters = []
    cb_t0 = time.time()

    for fold, (tr_idx, va_idx, X_tr_num, X_va_num, X_te_num) in enumerate(fold_data):
        X_tr_cb = build_catboost_df(X_tr_num, train_ext.iloc[tr_idx], raw_cat_cols, text_cols)
        X_va_cb = build_catboost_df(X_va_num, train_ext.iloc[va_idx], raw_cat_cols, text_cols)
        X_te_cb = build_catboost_df(X_te_num, test_ext, raw_cat_cols, text_cols)

        tr_pool = Pool(X_tr_cb, y_log[tr_idx], cat_features=raw_cat_cols, text_features=text_cols)
        va_pool = Pool(X_va_cb, y_log[va_idx], cat_features=raw_cat_cols, text_features=text_cols)
        te_pool = Pool(X_te_cb, cat_features=raw_cat_cols, text_features=text_cols)

        cb = CatBoostRegressor(
            iterations=2800,
            depth=best_cb_cfg["depth"],
            l2_leaf_reg=best_cb_cfg["l2_leaf_reg"],
            learning_rate=best_cb_cfg["learning_rate"],
            loss_function="RMSE",
            eval_metric="RMSE",
            task_type="CPU",
            thread_count=-1,
            random_seed=42 + fold,
            early_stopping_rounds=120,
            use_best_model=True,
        )
        cb_stream = CatBoostLogStream(logger, f"CatBoost Fold {fold}")
        cb.fit(tr_pool, eval_set=va_pool, verbose=400, log_cout=cb_stream)
        cb_stream.flush()

        va_log = np.clip(cb.predict(va_pool), 0.0, 14.0)
        te_log = np.clip(cb.predict(te_pool), 0.0, 14.0)
        oof_cat[va_idx] = np.expm1(va_log)
        test_cat += np.expm1(te_log) / 5.0
        cb_iters.append(int(cb.get_best_iteration()))

        elapsed = time.time() - cb_t0
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  --> [CatBoost最终训练 {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"BestIter={cb.get_best_iteration():4d} | Val Log-RMSE={rmse(y_log[va_idx], va_log):.5f} | "
            f"Val Raw-RMSE={rmse(y_raw[va_idx], oof_cat[va_idx]):.4f}"
        )

    cat_raw_rmse = rmse(y_raw, oof_cat)
    cat_log_rmse = rmse(y_log, np.log1p(np.clip(oof_cat, 0, None)))
    logger.info(f"[CatBoost 汇总] 5-Fold Log-RMSE={cat_log_rmse:.5f} | Raw-RMSE={cat_raw_rmse:.4f} | 最佳树数={cb_iters}")

    np.save(OUTPUTS_DIR / "oof_cat.npy", oof_cat)
    np.save(OUTPUTS_DIR / "test_cat.npy", test_cat)
    sub_cat = pd.DataFrame({"id": test_clean["id"].values, "price": test_cat})
    sub_cat.to_csv(SUB_DIR / "sub_04_catboost.csv", index=False)
    logger.info(f"已保存 CatBoost 提交文件: {SUB_DIR / 'sub_04_catboost.csv'} | 预测范围: {sub_cat['price'].min():.2f} ~ {sub_cat['price'].max():.2f}")

    oof_ridge = np.load(OUTPUTS_DIR / "oof_ridge.npy")
    oof_lgb = np.load(OUTPUTS_DIR / "oof_lgb.npy")
    blend_preview = 0.20 * oof_ridge + 0.30 * oof_lgb + 0.25 * oof_xgb + 0.25 * oof_cat
    logger.info("========== 阶段性横向对比 (OOF Raw-RMSE) ==========")
    logger.info(f"  1. Ridge (线性基线)  : {rmse(y_raw, oof_ridge):.4f}")
    logger.info(f"  2. LightGBM (调优)   : {rmse(y_raw, oof_lgb):.4f}")
    logger.info(f"  3. XGBoost (调优)    : {xgb_raw_rmse:.4f}")
    logger.info(f"  4. CatBoost (原生文本): {cat_raw_rmse:.4f}")
    logger.info(f"  * 初步四模融合预览   : {rmse(y_raw, blend_preview):.4f}")
    logger.info("========== XGBoost & CatBoost 流水线完成 ==========")


if __name__ == "__main__":
    main()