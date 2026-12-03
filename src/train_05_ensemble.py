import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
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


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    return f"{m}m{s:02d}s" if m > 0 else f"{s}s"


def train_lgb_power_cv(fold_data, all_cat_cols, y_raw, logger, power: float = 0.30):
    """训练一版温和幂变换 y^0.30 的 LightGBM，减轻 log1p 对高价商品的系统性低估"""
    logger.info(f"========== 1. 训练防高价低估补强模型: LightGBM (Power={power}) ==========")
    y_pow = np.power(y_raw, power)
    oof_pow = np.zeros(len(y_raw), dtype=np.float64)
    test_pow = np.zeros(len(fold_data[0][4]), dtype=np.float64)
    t0 = time.time()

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
        va_p = np.clip(model.predict(X_va), 1.0, None)
        te_p = np.clip(model.predict(X_te), 1.0, None)
        oof_pow[va_idx] = np.clip(np.power(va_p, 1.0 / power), 10.0, 600000.0)
        test_pow += np.clip(np.power(te_p, 1.0 / power), 10.0, 600000.0) / 5.0

        elapsed = time.time() - t0
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  [LGB-Power Fold {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"BestIter={model.best_iteration_:4d} | Val Raw-RMSE={rmse(y_raw[va_idx], oof_pow[va_idx]):.4f}"
        )

    return oof_pow, test_pow


def fit_convex_weights(preds_matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    """在非负且和为1的约束下求解最小化 RMSE 的线性融合权重"""
    n_models = preds_matrix.shape[1]
    w0 = np.ones(n_models) / n_models

    def loss_fn(w):
        blend = preds_matrix @ w
        return mean_squared_error(target / 1000.0, blend / 1000.0)

    res = minimize(
        loss_fn,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    logger = get_logger("ensemble", log_dir=LOGS_DIR, log_filename="08_ensemble.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0  # Fold 1~4（不含第0折单条57万表，更贴近常规测试集分布）

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    fold_data = cache["fold_data"]
    all_cat_cols = cache["all_cat_cols"]

    # 1. 补强幂变换 LightGBM
    oof_lgb_pow, test_lgb_pow = train_lgb_power_cv(fold_data, all_cat_cols, y_raw, logger, power=0.30)
    np.save(OUTPUTS_DIR / "oof_lgb_pow.npy", oof_lgb_pow)
    np.save(OUTPUTS_DIR / "test_lgb_pow.npy", test_lgb_pow)

    # 2. 汇总全部 6 个单模 OOF
    model_names = [
        "Ridge (线性基线)",
        "LightGBM (log1p)",
        "XGBoost (log1p)",
        "CatBoost (原生文本)",
        "PyTorch ResMLP (GPU)",
        "LightGBM-Pow (y^0.3)",
    ]
    oof_list = [
        np.load(OUTPUTS_DIR / "oof_ridge.npy"),
        np.load(OUTPUTS_DIR / "oof_lgb.npy"),
        np.load(OUTPUTS_DIR / "oof_xgb.npy"),
        np.load(OUTPUTS_DIR / "oof_cat.npy"),
        np.load(OUTPUTS_DIR / "oof_mlp.npy"),
        oof_lgb_pow,
    ]
    test_list = [
        np.load(OUTPUTS_DIR / "test_ridge.npy"),
        np.load(OUTPUTS_DIR / "test_lgb.npy"),
        np.load(OUTPUTS_DIR / "test_xgb.npy"),
        np.load(OUTPUTS_DIR / "test_cat.npy"),
        np.load(OUTPUTS_DIR / "test_mlp.npy"),
        test_lgb_pow,
    ]

    logger.info("========== 2. 六大模型全面横向对比 ==========")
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
            f"  {name:22s} | Log-RMSE={s_log:.5f} | R2(log)={r2_log:.4f} | "
            f"Raw-RMSE(全5折)={s_raw:8.2f} | Raw-RMSE(Fold1~4)={s_no_f0:7.2f} | MaxPred={oof_p.max():,.1f}"
        )
        summary_rows.append({"model": name, "log_rmse": s_log, "raw_all": s_raw, "raw_f14": s_no_f0})

    # 3. 嵌套 5 折交叉验证（严格验证融合策略不泄露、不过拟合单条极值）
    logger.info("========== 3. 嵌套 5-Fold 交叉验证融合与偏差校准 ==========")
    nested_raw_blend = np.zeros(len(y_raw), dtype=np.float64)
    nested_log_blend = np.zeros(len(y_raw), dtype=np.float64)
    fold_weights_raw = []
    fold_weights_log = []

    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        # 方案 A: 原始价格空间融合
        w_r = fit_convex_weights(oof_mat[tr_m], y_raw[tr_m])
        fold_weights_raw.append(w_r)
        nested_raw_blend[va_m] = oof_mat[va_m] @ w_r

        # 方案 B: 对数空间融合后还原
        w_l = fit_convex_weights(oof_log_mat[tr_m], y_log[tr_m])
        fold_weights_log.append(w_l)
        nested_log_blend[va_m] = np.expm1(oof_log_mat[va_m] @ w_l)

    # 方案 C: 稳健均衡多模融合（针对公共/私有榜双榜互补：排除对Fold0极端点过拟合，用 Fold1~4 寻优并嵌套检验）
    # 同时也测试无偏比例校准系数 scale * blend
    best_scale = 1.0
    best_cal_rmse = rmse(y_raw[mask_no_f0], nested_raw_blend[mask_no_f0])
    for sc in np.linspace(0.98, 1.12, 29):
        cur_rmse = rmse(y_raw[mask_no_f0], nested_raw_blend[mask_no_f0] * sc)
        if cur_rmse < best_cal_rmse:
            best_cal_rmse = cur_rmse
            best_scale = float(sc)

    mean_w_raw = np.mean(fold_weights_raw, axis=0)
    mean_w_log = np.mean(fold_weights_log, axis=0)

    # 再算一组专门用 Fold 1~4（常规价格分布）求解的稳健原始空间权重
    w_robust = fit_convex_weights(oof_mat[mask_no_f0], y_raw[mask_no_f0])
    robust_blend_oof = oof_mat @ w_robust

    logger.info(f"  [方案 A: Nested 原始空间加权] Log-RMSE={rmse(y_log, np.log1p(nested_raw_blend)):.5f} | Raw-All={rmse(y_raw, nested_raw_blend):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], nested_raw_blend[mask_no_f0]):.2f}")
    logger.info(f"    平均权重: {dict(zip(model_names, np.round(mean_w_raw, 3)))}")

    logger.info(f"  [方案 B: Nested 对数空间加权] Log-RMSE={rmse(y_log, np.log1p(nested_log_blend)):.5f} | Raw-All={rmse(y_raw, nested_log_blend):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], nested_log_blend[mask_no_f0]):.2f}")
    logger.info(f"    平均权重: {dict(zip(model_names, np.round(mean_w_log, 3)))}")

    logger.info(f"  [方案 C: 常规分布稳健加权]    Log-RMSE={rmse(y_log, np.log1p(robust_blend_oof)):.5f} | Raw-All={rmse(y_raw, robust_blend_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], robust_blend_oof[mask_no_f0]):.2f}")
    logger.info(f"    稳健权重: {dict(zip(model_names, np.round(w_robust, 3)))}")

    logger.info(f"  [方案 D: Jensen Smearing 校准 (scale={best_scale:.3f})] Raw-All={rmse(y_raw, nested_raw_blend * best_scale):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], nested_raw_blend[mask_no_f0] * best_scale):.2f}")

    # 生成两个互补性极强的最终提交：
    # 1) sub_final_ensemble.csv: 混合“原始空间稳健权重(70%) + 对数空间几何权重(30%)”，兼顾 Public(Ridge/MLP) 与 Private(CatBoost/LGBM)
    w_combo_raw = 0.5 * mean_w_raw + 0.5 * w_robust
    final_oof = 0.70 * (oof_mat @ w_combo_raw) + 0.30 * np.expm1(oof_log_mat @ mean_w_log)
    final_test = 0.70 * (test_mat @ w_combo_raw) + 0.30 * np.expm1(test_log_mat @ mean_w_log)
    final_test = np.clip(final_test, 10.0, None)

    logger.info(
        f"  --> [最终综合融合 sub_final_ensemble] Log-RMSE={rmse(y_log, np.log1p(final_oof)):.5f} | "
        f"Raw-All={rmse(y_raw, final_oof):.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], final_oof[mask_no_f0]):.2f}"
    )

    sub_final = pd.DataFrame({"id": test_clean["id"].values, "price": final_test})
    sub_final_path = SUB_DIR / "sub_final_ensemble.csv"
    sub_final.to_csv(sub_final_path, index=False)

    # 2) sub_06_ensemble_calibrated.csv: 若施加温和 Smearing 无偏尺度校准，方便你在 Kaggle 双比一次
    cal_test = np.clip(final_test * best_scale, 10.0, None)
    sub_cal = pd.DataFrame({"id": test_clean["id"].values, "price": cal_test})
    sub_cal_path = SUB_DIR / "sub_06_ensemble_calibrated.csv"
    sub_cal.to_csv(sub_cal_path, index=False)

    logger.info(f"已保存最终提交: {sub_final_path} | 范围: {sub_final['price'].min():.2f} ~ {sub_final['price'].max():.2f}")
    logger.info(f"已保存校准版提交: {sub_cal_path} (scale={best_scale:.3f}) | 范围: {sub_cal['price'].min():.2f} ~ {sub_cal['price'].max():.2f}")

    # 4. 误差诊断：查看验证集误差最大的 Top 6 商品
    logger.info("========== 4. 误差诊断 (OOF 误差最大 Top 6 商品) ==========")
    err_df = train_clean[["id", "name_clean", "category_clean", "brand_clean", "price"]].copy()
    err_df["pred"] = final_oof
    err_df["abs_err"] = np.abs(err_df["price"] - err_df["pred"])
    for _, r in err_df.sort_values("abs_err", ascending=False).head(6).iterrows():
        logger.info(
            f"  id={r['id']:5d} | 真实={r['price']:9.1f} | 预测={r['pred']:9.1f} | 误差={r['abs_err']:9.1f} | "
            f"brand={r['brand_clean']} | name={str(r['name_clean'])[:55]}"
        )

    # 5. 生成报告用高清对比图表
    logger.info("========== 5. 生成实验报告插图 ==========")
    summary_rows.append({
        "model": "Final Ensemble",
        "log_rmse": rmse(y_log, np.log1p(final_oof)),
        "raw_all": rmse(y_raw, final_oof),
        "raw_f14": rmse(y_raw[mask_no_f0], final_oof[mask_no_f0]),
    })
    sum_df = pd.DataFrame(summary_rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#7A8B99", "#4C72B0", "#55A868", "#DD8452", "#8172B3", "#64B5CD", "#C44E52"]
    axes[0].barh(sum_df["model"], sum_df["log_rmse"], color=colors)
    axes[0].set_title("5-Fold OOF Log-RMSE (Lower is Better)")
    axes[0].set_xlabel("Log-RMSE")
    axes[0].invert_yaxis()
    for i, v in enumerate(sum_df["log_rmse"]):
        axes[0].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9)

    axes[1].barh(sum_df["model"], sum_df["raw_f14"], color=colors)
    axes[1].set_title("OOF Raw-RMSE on Regular Folds 1-4 (Lower is Better)")
    axes[1].set_xlabel("Raw-RMSE (Rs.)")
    axes[1].invert_yaxis()
    for i, v in enumerate(sum_df["raw_f14"]):
        axes[1].text(v + 15, i, f"{v:.1f}", va="center", fontsize=9)

    plt.tight_layout()
    fig1_path = OUTPUTS_DIR / "report_model_comparison.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # 图2: 真实值 vs 预测值散点图（对数坐标）
    fig, ax = plt.subplots(figsize=(6.5, 6))
    y_true_log = np.log1p(y_raw)
    y_pred_log = np.log1p(final_oof)
    ax.scatter(y_true_log, y_pred_log, alpha=0.18, s=10, color="#4C72B0")
    lims = [min(y_true_log.min(), y_pred_log.min()), max(y_true_log.max(), y_pred_log.max())]
    ax.plot(lims, lims, "r--", linewidth=1.8, label="Ideal (y = x)")
    ax.set_xlabel("Actual log1p(price)")
    ax.set_ylabel("Predicted log1p(price)")
    ax.set_title(f"Final Ensemble: Actual vs Predicted (Log R2 = {r2_score(y_true_log, y_pred_log):.4f})")
    ax.legend()
    plt.tight_layout()
    fig2_path = OUTPUTS_DIR / "report_pred_vs_actual.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    logger.info(f"已保存报告图表: {fig1_path} 与 {fig2_path}")

    # 6. 导出报告所需的输入/输出展示样例
    logger.info("========== 6. 最终模型输入/输出样例展示 ==========")
    logger.info("--- [A] 验证集代表性样例（含真实价格对比） ---")
    val_pick_idxs = [
        err_df["price"].nsmallest(5).index[2],
        err_df.iloc[(err_df["price"] - 550).abs().argsort()[:1]].index[0],
        err_df.iloc[(err_df["price"] - 2500).abs().argsort()[:1]].index[0],
        err_df.iloc[(err_df["price"] - 18000).abs().argsort()[:1]].index[0],
        err_df["price"].nlargest(5).index[3],
    ]
    io_records = []
    for idx in val_pick_idxs:
        r = train_clean.loc[idx]
        pred_v = final_oof[idx]
        logger.info(
            f"  [Val id={r['id']}] name={str(r['name_clean'])[:50]} | cat={r['cat_1']}->{r['cat_leaf']} | "
            f"brand={r['brand_clean']} | rating={r['rating_num']} | pack={r['num_pack_of']} "
            f"==> 预测价格={pred_v:.2f} | 真实价格={r['price']:.2f}"
        )
        io_records.append({
            "split": "validation", "id": r["id"], "name_clean": r["name_clean"][:80],
            "category": r["category_clean"][:80], "brand": r["brand_clean"],
            "rating": r["rating_num"], "pack_of": r["num_pack_of"],
            "predicted_price": round(float(pred_v), 2), "true_price": round(float(r["price"]), 2),
        })

    logger.info("--- [B] 测试集预测输出样例 (test.csv 前3条) ---")
    for idx in [0, 1, 2]:
        r = test_clean.loc[idx]
        pred_v = final_test[idx]
        logger.info(
            f"  [Test id={r['id']}] name={str(r['name_clean'])[:50]} | cat={r['cat_1']}->{r['cat_leaf']} | "
            f"brand={r['brand_clean']} | rating={r['rating_num']} | pack={r['num_pack_of']} "
            f"==> 最终预测价格={pred_v:.2f}"
        )
        io_records.append({
            "split": "test", "id": r["id"], "name_clean": r["name_clean"][:80],
            "category": r["category_clean"][:80], "brand": r["brand_clean"],
            "rating": r["rating_num"], "pack_of": r["num_pack_of"],
            "predicted_price": round(float(pred_v), 2), "true_price": np.nan,
        })

    io_csv = OUTPUTS_DIR / "report_io_examples.csv"
    pd.DataFrame(io_records).to_csv(io_csv, index=False, encoding="utf-8-sig")
    logger.info(f"已导出报告样例表: {io_csv}")
    logger.info("========== 模型融合与报告素材生成完成 ==========")


if __name__ == "__main__":
    main()