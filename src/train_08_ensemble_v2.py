import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, r2_score

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils_log import get_logger

LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"
SUB_DIR = BASE_DIR / "submissions"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fit_convex_weights(preds_matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    n_models = preds_matrix.shape[1]
    w0 = np.ones(n_models) / n_models
    scale_norm = max(float(np.std(target)), 1e-6)

    def loss_fn(w):
        blend = preds_matrix @ w
        return mean_squared_error(target / scale_norm, blend / scale_norm)

    res = minimize(
        loss_fn,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-10, "maxiter": 600},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    logger = get_logger("ensemble_v2", log_dir=LOGS_DIR, log_filename="12_ensemble_v2.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0

    candidates = [
        ("Ridge (线性基线)", "oof_ridge.npy", "test_ridge.npy"),
        ("LightGBM (log1p)", "oof_lgb.npy", "test_lgb.npy"),
        ("XGBoost (log1p)", "oof_xgb.npy", "test_xgb.npy"),
        ("CatBoost (原生文本)", "oof_cat.npy", "test_cat.npy"),
        ("PyTorch ResMLP (浅层)", "oof_mlp.npy", "test_mlp.npy"),
        ("DeepMM SwiGLU (深层)", "oof_deep_mm.npy", "test_deep_mm.npy"),
        ("LightGBM-Pow (y^0.3)", "oof_lgb_pow.npy", "test_lgb_pow.npy"),
        ("ModernBERT-base", "oof_modernbert.npy", "test_modernbert.npy"),
        ("RealMLP-TD (2024)", "oof_realmlp.npy", "test_realmlp.npy"),
        ("TabM-D (2025)", "oof_tabm.npy", "test_tabm.npy"),
    ]

    model_names, oof_list, test_list = [], [], []
    for name, oof_f, test_f in candidates:
        oof_p = OUTPUTS_DIR / oof_f
        test_p = OUTPUTS_DIR / test_f
        if oof_p.exists() and test_p.exists():
            model_names.append(name)
            oof_list.append(np.load(oof_p))
            test_list.append(np.load(test_p))
        else:
            logger.warning(f"未找到 {name} ({oof_f})，已自动跳过。")

    logger.info(f"========== 1. 已加载 {len(model_names)} 个异构单模横向对比 ==========")
    oof_mat = np.column_stack(oof_list)
    test_mat = np.column_stack(test_list)
    oof_log_mat = np.log1p(np.clip(oof_mat, 0.0, None))
    test_log_mat = np.log1p(np.clip(test_mat, 0.0, None))

    summary_rows = []
    for name, oof_p in zip(model_names, oof_list):
        s_log = rmse(y_log, np.log1p(np.clip(oof_p, 0.0, None)))
        s_raw = rmse(y_raw, oof_p)
        s_no_f0 = rmse(y_raw[mask_no_f0], oof_p[mask_no_f0])
        r2_log = float(r2_score(y_log, np.log1p(np.clip(oof_p, 0.0, None))))
        logger.info(
            f"  {name:24s} | Log-RMSE={s_log:.5f} | R2(log)={r2_log:.4f} | "
            f"Raw-RMSE(全5折)={s_raw:8.2f} | Raw-RMSE(Fold1~4)={s_no_f0:7.2f} | MaxPred={oof_p.max():,.1f}"
        )
        summary_rows.append({"model": name, "log_rmse": s_log, "raw_all": s_raw, "raw_f14": s_no_f0})

    logger.info("========== 2. 嵌套 5-Fold 交叉验证最优权重求解 ==========")
    nested_raw_blend = np.zeros(len(y_raw), dtype=np.float64)
    nested_log_blend = np.zeros(len(y_raw), dtype=np.float64)
    fold_weights_raw, fold_weights_log = [], []

    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        w_r = fit_convex_weights(oof_mat[tr_m], y_raw[tr_m])
        fold_weights_raw.append(w_r)
        nested_raw_blend[va_m] = oof_mat[va_m] @ w_r

        w_l = fit_convex_weights(oof_log_mat[tr_m], y_log[tr_m])
        fold_weights_log.append(w_l)
        nested_log_blend[va_m] = np.expm1(oof_log_mat[va_m] @ w_l)

    mean_w_raw = np.mean(fold_weights_raw, axis=0)
    mean_w_log = np.mean(fold_weights_log, axis=0)
    w_robust = fit_convex_weights(oof_mat[mask_no_f0], y_raw[mask_no_f0])
    robust_blend_oof = oof_mat @ w_robust

    logger.info(
        f"  [方案 A: Nested 原始空间加权] Log-RMSE={rmse(y_log, np.log1p(nested_raw_blend)):.5f} | "
        f"Raw-All={rmse(y_raw, nested_raw_blend):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], nested_raw_blend[mask_no_f0]):.2f}"
    )
    logger.info(f"    权重(Raw): { {k: round(float(v), 3) for k, v in zip(model_names, mean_w_raw) if v >= 0.005} }")

    logger.info(
        f"  [方案 B: Nested 对数空间加权] Log-RMSE={rmse(y_log, np.log1p(nested_log_blend)):.5f} | "
        f"Raw-All={rmse(y_raw, nested_log_blend):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], nested_log_blend[mask_no_f0]):.2f}"
    )
    logger.info(f"    权重(Log): { {k: round(float(v), 3) for k, v in zip(model_names, mean_w_log) if v >= 0.005} }")

    logger.info(
        f"  [方案 C: 常规分布稳健加权]    Log-RMSE={rmse(y_log, np.log1p(robust_blend_oof)):.5f} | "
        f"Raw-All={rmse(y_raw, robust_blend_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], robust_blend_oof[mask_no_f0]):.2f}"
    )
    logger.info(f"    权重(Robust): { {k: round(float(v), 3) for k, v in zip(model_names, w_robust) if v >= 0.005} }")

    # 混合原始空间稳健权重(70%) + 对数空间几何权重(30%)
    w_combo_raw = 0.5 * mean_w_raw + 0.5 * w_robust
    base_oof = np.clip(0.70 * (oof_mat @ w_combo_raw) + 0.30 * np.expm1(oof_log_mat @ mean_w_log), 10.0, None)
    base_test = np.clip(0.70 * (test_mat @ w_combo_raw) + 0.30 * np.expm1(test_log_mat @ mean_w_log), 10.0, None)

    best_scale = 1.0
    best_cal_rmse = rmse(y_raw[mask_no_f0], base_oof[mask_no_f0])
    for sc in np.linspace(1.00, 1.10, 21):
        cur_rmse = rmse(y_raw[mask_no_f0], base_oof[mask_no_f0] * sc)
        if cur_rmse < best_cal_rmse:
            best_cal_rmse = cur_rmse
            best_scale = float(sc)

    cal_oof = np.clip(base_oof * best_scale, 10.0, None)
    cal_test = np.clip(base_test * best_scale, 10.0, None)

    logger.info(
        f"  --> [sub_12_ensemble_v2 (未校准)]            Log-RMSE={rmse(y_log, np.log1p(base_oof)):.5f} | "
        f"Raw-All={rmse(y_raw, base_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], base_oof[mask_no_f0]):.2f}"
    )
    logger.info(
        f"  --> [sub_13_ensemble_v2_calibrated (s={best_scale:.3f})] Log-RMSE={rmse(y_log, np.log1p(cal_oof)):.5f} | "
        f"Raw-All={rmse(y_raw, cal_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], cal_oof[mask_no_f0]):.2f}"
    )

    p12 = SUB_DIR / "sub_12_ensemble_v2.csv"
    p13 = SUB_DIR / "sub_13_ensemble_v2_calibrated.csv"
    pd.DataFrame({"id": test_clean["id"].values, "price": base_test}).to_csv(p12, index=False)
    pd.DataFrame({"id": test_clean["id"].values, "price": cal_test}).to_csv(p13, index=False)
    logger.info(f"已保存提交文件: {p12} | 范围: {base_test.min():.2f} ~ {base_test.max():.2f}")
    logger.info(f"已保存提交文件: {p13} | 范围: {cal_test.min():.2f} ~ {cal_test.max():.2f}")

    # 生成 v2 对比图
    summary_rows.append({
        "model": "Ensemble v2 (Cal)",
        "log_rmse": rmse(y_log, np.log1p(cal_oof)),
        "raw_all": rmse(y_raw, cal_oof),
        "raw_f14": rmse(y_raw[mask_no_f0], cal_oof[mask_no_f0]),
    })
    sum_df = pd.DataFrame(summary_rows)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(sum_df) - 1)] + ["#C44E52"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    axes[0].barh(sum_df["model"], sum_df["log_rmse"], color=colors)
    axes[0].set_title("All Models 5-Fold OOF Log-RMSE (Lower is Better)")
    axes[0].set_xlabel("Log-RMSE")
    axes[0].invert_yaxis()
    for i, v in enumerate(sum_df["log_rmse"]):
        axes[0].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8.5)

    axes[1].barh(sum_df["model"], sum_df["raw_f14"], color=colors)
    axes[1].set_title("OOF Raw-RMSE on Regular Folds 1-4 (Lower is Better)")
    axes[1].set_xlabel("Raw-RMSE (Rs.)")
    axes[1].invert_yaxis()
    for i, v in enumerate(sum_df["raw_f14"]):
        axes[1].text(v + 15, i, f"{v:.1f}", va="center", fontsize=8.5)

    plt.tight_layout()
    fig_path = OUTPUTS_DIR / "report_model_comparison_v2.png"
    plt.savefig(fig_path, dpi=200)
    plt.close()
    logger.info(f"已保存 v2 对比图: {fig_path}")
    logger.info("========== 融合 v2 流水线完成 ==========")


if __name__ == "__main__":
    main()