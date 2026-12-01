import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_squared_error

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fe_tabular import add_static_domain_features, build_fold_tabular_features
from utils_log import get_logger

LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"
SUB_DIR = BASE_DIR / "submissions"

optuna.logging.set_verbosity(optuna.logging.WARNING)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_lgb_logger_callback(logger, fold: int, period: int = 200):
    def _callback(env):
        if env.iteration == 0 or (env.iteration + 1) % period == 0:
            tr_loss = env.evaluation_result_list[0][2]
            va_loss = env.evaluation_result_list[1][2]
            logger.info(
                f"  [LGBM Fold {fold}] Iter {env.iteration + 1:4d} | "
                f"Train-RMSE(log): {tr_loss:.5f} | Val-RMSE(log): {va_loss:.5f}"
            )

    _callback.order = 10
    return _callback


def evaluate_lgb_cv(fold_data, cols_subset, cat_cols_all, y_raw, y_log, params, logger=None, log_iters=False):
    oof_pred = np.zeros(len(y_raw), dtype=np.float64)
    test_pred = np.zeros(len(fold_data[0][4]), dtype=np.float64)
    cat_cols = [c for c in cols_subset if c in cat_cols_all]
    best_iters = []

    for fold, (tr_idx, va_idx, X_tr_full, X_va_full, X_te_full) in enumerate(fold_data):
        X_tr = X_tr_full[cols_subset]
        X_va = X_va_full[cols_subset]
        X_te = X_te_full[cols_subset]

        model = lgb.LGBMRegressor(**params, random_state=42 + fold, n_jobs=-1, verbose=-1)
        callbacks = [lgb.early_stopping(100, verbose=False)]
        if log_iters and logger is not None:
            callbacks.append(make_lgb_logger_callback(logger, fold, period=200))

        model.fit(
            X_tr, y_log[tr_idx],
            eval_set=[(X_tr, y_log[tr_idx]), (X_va, y_log[va_idx])],
            eval_names=["train", "valid"],
            eval_metric="rmse",
            categorical_feature=cat_cols,
            callbacks=callbacks,
        )

        va_log = np.clip(model.predict(X_va), 0.0, 14.0)
        te_log = np.clip(model.predict(X_te), 0.0, 14.0)
        oof_pred[va_idx] = np.expm1(va_log)
        test_pred += np.expm1(te_log) / 5.0
        best_iters.append(model.best_iteration_)

        if log_iters and logger is not None:
            f_raw_rmse = rmse(y_raw[va_idx], oof_pred[va_idx])
            f_log_rmse = rmse(y_log[va_idx], va_log)
            logger.info(
                f"  --> Fold {fold} BestIter={model.best_iteration_:4d} | "
                f"Val Log-RMSE={f_log_rmse:.5f} | Val Raw-RMSE={f_raw_rmse:.4f}"
            )

    total_raw_rmse = rmse(y_raw, oof_pred)
    total_log_rmse = rmse(y_log, np.log1p(np.clip(oof_pred, 0, None)))
    return total_raw_rmse, total_log_rmse, oof_pred, test_pred, best_iters


def main():
    logger = get_logger("lgb_suite", log_dir=LOGS_DIR, log_filename="05_lgb.log")

    logger.info("========== 1. 加载数据并构建/读取 5-Fold 进阶表格特征 ==========")
    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")

    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    cache_path = OUTPUTS_DIR / "tabular_fold_cache.pkl"
    if cache_path.exists():
        logger.info(f"检测到特征缓存，直接加载: {cache_path}")
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        fold_data = cache["fold_data"]
        feature_groups = cache["feature_groups"]
        all_cat_cols = cache["all_cat_cols"]
    else:
        logger.info("添加静态领域特征与物理规格数值...")
        train_ext = add_static_domain_features(train_clean)
        test_ext = add_static_domain_features(test_clean)

        fold_data = []
        feature_groups = None
        all_cat_cols = None
        for fold in range(5):
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            X_tr, X_va, X_te, fg, cat_cols = build_fold_tabular_features(
                train_ext.iloc[tr_idx], train_ext.iloc[va_idx], test_ext, y_log[tr_idx], seed=42 + fold
            )
            fold_data.append((tr_idx, va_idx, X_tr, X_va, X_te))
            feature_groups = fg
            all_cat_cols = cat_cols
            logger.info(f"  Fold {fold} 表格特征构建完成: 维度={X_tr.shape}")

        with open(cache_path, "wb") as f:
            pickle.dump(
                {"fold_data": fold_data, "feature_groups": feature_groups, "all_cat_cols": all_cat_cols},
                f,
            )
        logger.info(f"已保存 5-Fold 特征缓存供后续 XGB/CatBoost/MLP 复用: {cache_path}")

    all_cols = (
        feature_groups["g1_base"]
        + feature_groups["g2_text_svd"]
        + feature_groups["g3_specs"]
        + feature_groups["g4_te_inter"]
    )
    logger.info(
        f"特征分组明细 -> G1基础:{len(feature_groups['g1_base'])}, G2文本SVD:{len(feature_groups['g2_text_svd'])}, "
        f"G3规格:{len(feature_groups['g3_specs'])}, G4目标编码交互:{len(feature_groups['g4_te_inter'])}, 总计:{len(all_cols)}"
    )

    # 2. 特征消融实验（默认参数）
    logger.info("========== 2. 特征工程消融实验 (LightGBM 默认参数) ==========")
    default_params = {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
    }
    ablation_stages = [
        ("Stage 1: 仅基础特征 (G1)", feature_groups["g1_base"]),
        ("Stage 2: +解密文本SVD (G1+G2)", feature_groups["g1_base"] + feature_groups["g2_text_svd"]),
        ("Stage 3: +Ruby规格解析特征 (G1+G2+G3)", feature_groups["g1_base"] + feature_groups["g2_text_svd"] + feature_groups["g3_specs"]),
        ("Stage 4: +嵌套目标编码与交互 (全部特征)", all_cols),
    ]
    for stage_name, cols in ablation_stages:
        raw_s, log_s, _, _, _ = evaluate_lgb_cv(fold_data, cols, all_cat_cols, y_raw, y_log, default_params)
        logger.info(f"  [{stage_name}] ({len(cols):3d}特征) -> Log-RMSE={log_s:.5f} | Raw-RMSE={raw_s:.4f}")

    # 3. Optuna 自动超参数调优（目标最小化 5-Fold Log-RMSE 兼顾长尾稳健性与整体精度）
    logger.info("========== 3. Optuna 超参数自动调优 (15 Trials) ==========")

    def objective(trial):
        params = {
            "n_estimators": 2500,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "max_depth": trial.suggest_int("max_depth", 6, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        raw_s, log_s, _, _, _ = evaluate_lgb_cv(fold_data, all_cols, all_cat_cols, y_raw, y_log, params)
        logger.info(
            f"  [Optuna Trial {trial.number:2d}] Log-RMSE={log_s:.5f} | Raw-RMSE={raw_s:.4f} | "
            f"lr={params['learning_rate']:.4f}, leaves={params['num_leaves']}, depth={params['max_depth']}, "
            f"min_child={params['min_child_samples']}, colsample={params['colsample_bytree']:.2f}"
        )
        return log_s

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=15)

    best_params = study.best_params.copy()
    best_params.update({"n_estimators": 3500, "subsample_freq": 1})
    logger.info(f"Optuna 最优参数: {best_params}")

    # 4. 使用最优参数进行最终 5-Fold 训练并记录过程日志
    logger.info("========== 4. 最优 LightGBM 5-Fold 最终训练 ==========")
    final_raw_rmse, final_log_rmse, oof_lgb, test_lgb, best_iters = evaluate_lgb_cv(
        fold_data, all_cols, all_cat_cols, y_raw, y_log, best_params, logger=logger, log_iters=True
    )

    logger.info("========== LightGBM 实验汇总 ==========")
    logger.info(f"最终 5-Fold OOF Log-RMSE : {final_log_rmse:.5f}")
    logger.info(f"最终 5-Fold OOF Raw-RMSE : {final_raw_rmse:.4f}")
    logger.info(f"各折最佳迭代树数: {best_iters}")

    # 输出 Top 15 特征重要性（最后一折参考）
    np.save(OUTPUTS_DIR / "oof_lgb.npy", oof_lgb)
    np.save(OUTPUTS_DIR / "test_lgb.npy", test_lgb)

    sub = pd.DataFrame({"id": test_clean["id"].values, "price": test_lgb})
    sub_path = SUB_DIR / "sub_02_lgb.csv"
    sub.to_csv(sub_path, index=False)
    logger.info(f"已生成提交文件: {sub_path} | 预测范围: {sub['price'].min():.2f} ~ {sub['price'].max():.2f}")
    logger.info("========== LightGBM 流水线完成 ==========")


if __name__ == "__main__":
    main()