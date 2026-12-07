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
    logger = get_logger("ensemble_v3", log_dir=LOGS_DIR, log_filename="18_ensemble_v3.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0

    # 在 train_08_ensemble_v2 基础上，新增调参后的 v2/v3 模型（自动排除已崩的 deep_mm_v2）
    candidates = [
        ("Ridge v1 (线性基线)",       "oof_ridge.npy",          "test_ridge.npy"),
        ("Ridge v2 (调参+字符)",      "oof_ridge_v2.npy",       "test_ridge_v2.npy"),
        ("LightGBM (log1p)",          "oof_lgb.npy",            "test_lgb.npy"),
        ("XGBoost (log1p)",           "oof_xgb.npy",            "test_xgb.npy"),
        ("CatBoost v1 (原生文本)",    "oof_cat.npy",            "test_cat.npy"),
        ("CatBoost v2 (4500树)",      "oof_cat_v2.npy",         "test_cat_v2.npy"),
        ("PyTorch ResMLP (浅层)",     "oof_mlp.npy",            "test_mlp.npy"),
        ("04b DeepMM v1 (SwiGLU)",    "oof_deep_mm.npy",        "test_deep_mm.npy"),
        ("04b DeepMM v3 (WideDeep)",  "oof_04b_deep_mm_v3.npy", "test_04b_deep_mm_v3.npy"),
        ("LightGBM-Pow v1 (y^0.3)",   "oof_lgb_pow.npy",        "test_lgb_pow.npy"),
        ("LightGBM-Pow v2 (调参)",    "oof_lgb_pow_v2.npy",     "test_lgb_pow_v2.npy"),
        ("ModernBERT-base",           "oof_modernbert.npy",     "test_modernbert.npy"),
        ("RealMLP-TD (2024)",         "oof_realmlp.npy",        "test_realmlp.npy"),
        ("TabM-D (2025)",             "oof_tabm.npy",           "test_tabm.npy"),
    ]

    model_names, oof_list, test_list = [], [], []
    for name, oof_f, test_f in candidates:
        oof_p = OUTPUTS_DIR / oof_f
        test_p = OUTPUTS_DIR / test_f
        if oof_p.exists() and test_p.exists():
            o_arr = np.load(oof_p)
            t_arr = np.load(test_p)
            if len(o_arr) == len(y_raw) and not np.isnan(o_arr).any() and not np.isnan(t_arr).any():
                model_names.append(name)
                oof_list.append(o_arr)
                test_list.append(t_arr)
            else:
                logger.warning(f"{name} 数据存在 NaN 或长度不匹配，已跳过。")
        else:
            logger.info(f"未检测到 {name} ({oof_f})，自动跳过。")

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
            f"  {name:26s} | Log-RMSE={s_log:.5f} | R2(log)={r2_log:.4f} | "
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
        f"  --> [sub_19_ensemble_v3 (未校准)]               Log-RMSE={rmse(y_log, np.log1p(base_oof)):.5f} | "
        f"Raw-All={rmse(y_raw, base_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], base_oof[mask_no_f0]):.2f}"
    )
    logger.info(
        f"  --> [sub_20_ensemble_v3_calibrated (s={best_scale:.3f})] Log-RMSE={rmse(y_log, np.log1p(cal_oof)):.5f} | "
        f"Raw-All={rmse(y_raw, cal_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], cal_oof[mask_no_f0]):.2f}"
    )

    p19 = SUB_DIR / "sub_19_ensemble_v3.csv"
    p20 = SUB_DIR / "sub_20_ensemble_v3_calibrated.csv"
    pd.DataFrame({"id": test_clean["id"].values, "price": base_test}).to_csv(p19, index=False)
    pd.DataFrame({"id": test_clean["id"].values, "price": cal_test}).to_csv(p20, index=False)
    logger.info(f"已保存提交文件: {p19} | 范围: {base_test.min():.2f} ~ {base_test.max():.2f}")
    logger.info(f"已保存提交文件: {p20} | 范围: {cal_test.min():.2f} ~ {cal_test.max():.2f}")

    # 生成 v3 对比图与拟合散点图
    summary_rows.append({
        "model": "Ensemble v3 (Cal)",
        "log_rmse": rmse(y_log, np.log1p(cal_oof)),
        "raw_all": rmse(y_raw, cal_oof),
        "raw_f14": rmse(y_raw[mask_no_f0], cal_oof[mask_no_f0]),
    })
    sum_df = pd.DataFrame(summary_rows)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(sum_df) - 1)] + ["#C44E52"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    axes[0].barh(sum_df["model"], sum_df["log_rmse"], color=colors)
    axes[0].set_title("All Models 5-Fold OOF Log-RMSE (Lower is Better)")
    axes[0].set_xlabel("Log-RMSE")
    axes[0].invert_yaxis()
    for i, v in enumerate(sum_df["log_rmse"]):
        axes[0].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8)

    axes[1].barh(sum_df["model"], sum_df["raw_f14"], color=colors)
    axes[1].set_title("OOF Raw-RMSE on Regular Folds 1-4 (Lower is Better)")
    axes[1].set_xlabel("Raw-RMSE (Rs.)")
    axes[1].invert_yaxis()
    for i, v in enumerate(sum_df["raw_f14"]):
        axes[1].text(v + 15, i, f"{v:.1f}", va="center", fontsize=8)

    plt.tight_layout()
    fig1_path = OUTPUTS_DIR / "report_model_comparison_v3.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 6))
    y_true_log = np.log1p(y_raw)
    y_pred_log = np.log1p(cal_oof)
    ax.scatter(y_true_log, y_pred_log, alpha=0.18, s=10, color="#4C72B0")
    lims = [min(y_true_log.min(), y_pred_log.min()), max(y_true_log.max(), y_pred_log.max())]
    ax.plot(lims, lims, "r--", linewidth=1.8, label="Ideal (y = x)")
    ax.set_xlabel("Actual log1p(price)")
    ax.set_ylabel("Predicted log1p(price)")
    ax.set_title(f"Ensemble v3: Actual vs Predicted (Log R2 = {r2_score(y_true_log, y_pred_log):.4f})")
    ax.legend()
    plt.tight_layout()
    fig2_path = OUTPUTS_DIR / "report_pred_vs_actual_v3.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    logger.info(f"已保存 v3 报告图表: {fig1_path} 与 {fig2_path}")

    # 导出 v3 报告输入/输出样例表
    err_df = train_clean[["id", "price"]].copy()
    val_pick_idxs = [
        err_df["price"].nsmallest(5).index[2],
        err_df.iloc[(err_df["price"] - 550).abs().argsort()[:1]].index[0],
        err_df.iloc[(err_df["price"] - 2500).abs().argsort()[:1]].index[0],
        err_df.iloc[(err_df["price"] - 18000).abs().argsort()[:1]].index[0],
        err_df["price"].nlargest(5).index[3],
    ]
    io_records = []
    logger.info("========== 3. v3 预测输入/输出样例展示 ==========")
    for idx in val_pick_idxs:
        r = train_clean.loc[idx]
        pred_v = cal_oof[idx]
        logger.info(
            f"  [Val id={r['id']}] name={str(r['name_clean'])[:48]} | cat={r['cat_1']}->{r['cat_leaf']} | "
            f"brand={r['brand_clean']} | pack={r['num_pack_of']} ==> 预测={pred_v:.2f} | 真实={r['price']:.2f}"
        )
        io_records.append({
            "split": "validation", "id": r["id"], "name_clean": r["name_clean"][:80],
            "category": r["category_clean"][:80], "brand": r["brand_clean"],
            "rating": r["rating_num"], "pack_of": r["num_pack_of"],
            "predicted_price": round(float(pred_v), 2), "true_price": round(float(r["price"]), 2),
        })

    for idx in [0, 1, 2]:
        r = test_clean.loc[idx]
        pred_v = cal_test[idx]
        logger.info(
            f"  [Test id={r['id']}] name={str(r['name_clean'])[:48]} | cat={r['cat_1']}->{r['cat_leaf']} | "
            f"brand={r['brand_clean']} | pack={r['num_pack_of']} ==> 预测={pred_v:.2f}"
        )
        io_records.append({
            "split": "test", "id": r["id"], "name_clean": r["name_clean"][:80],
            "category": r["category_clean"][:80], "brand": r["brand_clean"],
            "rating": r["rating_num"], "pack_of": r["num_pack_of"],
            "predicted_price": round(float(pred_v), 2), "true_price": np.nan,
        })

    io_csv = OUTPUTS_DIR / "report_io_examples_v3.csv"
    pd.DataFrame(io_records).to_csv(io_csv, index=False, encoding="utf-8-sig")
    logger.info(f"已导出 v3 样例表: {io_csv}")
    logger.info("========== 整合版 Ensemble v3 完成 ==========")


if __name__ == "__main__":
    main()