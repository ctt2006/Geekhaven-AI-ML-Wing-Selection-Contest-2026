import gc
import inspect
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from pytabkit import RealMLP_TD_Regressor, TabM_D_Regressor
from sklearn.impute import SimpleImputer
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


def prepare_pytabkit_fold(X_tr_df: pd.DataFrame, X_va_df: pd.DataFrame, X_te_df: pd.DataFrame):
    """为 PyTabKit 准备无缺失值的数值列 + 明确类型的类别列"""
    cat_cols = [c for c in X_tr_df.columns if c.startswith("cat_id_")]
    cont_cols = [c for c in X_tr_df.columns if not c.startswith("cat_id_")]

    imputer = SimpleImputer(strategy="median")
    tr_cont = np.nan_to_num(imputer.fit_transform(X_tr_df[cont_cols].values), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    va_cont = np.nan_to_num(imputer.transform(X_va_df[cont_cols].values), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    te_cont = np.nan_to_num(imputer.transform(X_te_df[cont_cols].values), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    X_tr = pd.DataFrame(tr_cont, columns=cont_cols)
    X_va = pd.DataFrame(va_cont, columns=cont_cols)
    X_te = pd.DataFrame(te_cont, columns=cont_cols)

    for c in cat_cols:
        X_tr[c] = X_tr_df[c].values.astype(str)
        X_va[c] = X_va_df[c].values.astype(str)
        X_te[c] = X_te_df[c].values.astype(str)

    return X_tr, X_va, X_te, cat_cols


def build_model(model_cls, device: str, seed: int):
    """安全构造 PyTabKit 模型，兼容不同小版本构造参数"""
    sig = inspect.signature(model_cls.__init__)
    params = sig.parameters
    kwargs = {}
    if "device" in params:
        kwargs["device"] = device
    if "random_state" in params:
        kwargs["random_state"] = seed
    if "n_cv" in params:
        kwargs["n_cv"] = 1
    if "verbosity" in params:
        kwargs["verbosity"] = 0
    return model_cls(**kwargs)


def run_5fold_pytabkit(model_name: str, model_cls, prepared_folds, y_raw, y_log, device: str, logger):
    logger.info(f"========== 开始训练 {model_name} (设备: {device}) ==========")
    n_train = len(y_raw)
    n_test = len(prepared_folds[0][4])
    oof_pred = np.zeros(n_train, dtype=np.float64)
    test_pred = np.zeros(n_test, dtype=np.float64)
    t0 = time.time()

    for fold, (tr_idx, va_idx, X_tr, X_va, X_te, cat_cols) in enumerate(prepared_folds):
        f_t0 = time.time()
        model = build_model(model_cls, device=device, seed=42 + fold)
        model.fit(X_tr, y_log[tr_idx], X_va, y_log[va_idx], cat_col_names=cat_cols)

        va_log = np.clip(np.asarray(model.predict(X_va), dtype=np.float64).ravel(), 0.0, 14.0)
        te_log = np.clip(np.asarray(model.predict(X_te), dtype=np.float64).ravel(), 0.0, 14.0)

        oof_pred[va_idx] = np.expm1(va_log)
        test_pred += np.expm1(te_log) / 5.0

        elapsed = time.time() - t0
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  [{model_name} Fold {fold+1}/5 ({(fold+1)*20:3d}%) | 本折耗时 {fmt_time(time.time() - f_t0)} | "
            f"总已用 {fmt_time(elapsed)} | 本模型预计剩余 {fmt_time(eta)}] "
            f"Val Log-RMSE={rmse(y_log[va_idx], va_log):.5f} | Val Raw-RMSE={rmse(y_raw[va_idx], oof_pred[va_idx]):.2f}"
        )

        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    total_log = rmse(y_log, np.log1p(np.clip(oof_pred, 0.0, None)))
    total_raw = rmse(y_raw, oof_pred)
    logger.info(
        f"==> [{model_name} 5-Fold 汇总] Log-RMSE={total_log:.5f} | Raw-RMSE(全5折)={total_raw:.2f} | "
        f"预测范围: {test_pred.min():.2f} ~ {test_pred.max():.2f}"
    )
    return oof_pred, test_pred


def main():
    logger = get_logger("tabm_realmlp", log_dir=LOGS_DIR, log_filename="11_tabm_realmlp.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    fold_data = cache["fold_data"]

    logger.info("========== 1. 准备 5-Fold 无缺失表格输入 ==========")
    prepared_folds = []
    for fold, (tr_idx, va_idx, X_tr_df, X_va_df, X_te_df) in enumerate(fold_data):
        X_tr, X_va, X_te, cat_cols = prepare_pytabkit_fold(X_tr_df, X_va_df, X_te_df)
        prepared_folds.append((tr_idx, va_idx, X_tr, X_va, X_te, cat_cols))
    logger.info(f"准备完毕 -> 维度={prepared_folds[0][2].shape}, 类别列数={len(prepared_folds[0][5])}")

    # 2. RealMLP-TD (NeurIPS 2024)
    oof_realmlp, test_realmlp = run_5fold_pytabkit(
        "RealMLP-TD", RealMLP_TD_Regressor, prepared_folds, y_raw, y_log, device, logger
    )
    np.save(OUTPUTS_DIR / "oof_realmlp.npy", oof_realmlp)
    np.save(OUTPUTS_DIR / "test_realmlp.npy", test_realmlp)
    sub_realmlp = pd.DataFrame({"id": test_clean["id"].values, "price": test_realmlp})
    sub_realmlp.to_csv(SUB_DIR / "sub_10_realmlp.csv", index=False)
    logger.info(f"已保存提交文件: {SUB_DIR / 'sub_10_realmlp.csv'}")

    # 3. TabM-D (ICLR 2025)
    oof_tabm, test_tabm = run_5fold_pytabkit(
        "TabM-D", TabM_D_Regressor, prepared_folds, y_raw, y_log, device, logger
    )
    np.save(OUTPUTS_DIR / "oof_tabm.npy", oof_tabm)
    np.save(OUTPUTS_DIR / "test_tabm.npy", test_tabm)
    sub_tabm = pd.DataFrame({"id": test_clean["id"].values, "price": test_tabm})
    sub_tabm.to_csv(SUB_DIR / "sub_11_tabm.csv", index=False)
    logger.info(f"已保存提交文件: {SUB_DIR / 'sub_11_tabm.csv'}")

    logger.info("========== RealMLP & TabM 实验全部完成 ==========")


if __name__ == "__main__":
    main()