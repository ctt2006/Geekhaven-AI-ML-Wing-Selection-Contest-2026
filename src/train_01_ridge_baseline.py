import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def build_fold_features(tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame):
    """
    严格在每一折训练集内部 fit 特征转换器，再 transform 到验证集与测试集（零数据泄露）。
    """
    # 1. 多字段 TF-IDF 稀疏文本特征
    tfidf_name = TfidfVectorizer(
        ngram_range=(1, 2), max_features=25000, min_df=2, sublinear_tf=True
    )
    tfidf_desc = TfidfVectorizer(
        ngram_range=(1, 2), max_features=40000, min_df=3, sublinear_tf=True
    )
    tfidf_spec = TfidfVectorizer(
        ngram_range=(1, 2), max_features=15000, min_df=2, sublinear_tf=True
    )

    X_tr_name = tfidf_name.fit_transform(tr_df["name_clean"].fillna(""))
    X_va_name = tfidf_name.transform(va_df["name_clean"].fillna(""))
    X_te_name = tfidf_name.transform(te_df["name_clean"].fillna(""))

    X_tr_desc = tfidf_desc.fit_transform(tr_df["desc_clean"].fillna(""))
    X_va_desc = tfidf_desc.transform(va_df["desc_clean"].fillna(""))
    X_te_desc = tfidf_desc.transform(te_df["desc_clean"].fillna(""))

    X_tr_spec = tfidf_spec.fit_transform(tr_df["specs_text"].fillna(""))
    X_va_spec = tfidf_spec.transform(va_df["specs_text"].fillna(""))
    X_te_spec = tfidf_spec.transform(te_df["specs_text"].fillna(""))

    # 2. 类别字段 One-Hot 编码
    cat_cols = ["cat_1", "cat_2", "cat_3", "cat_4", "cat_5", "cat_leaf", "brand_clean"]
    cat_cols += [c for c in tr_df.columns if c.startswith("spec_")]

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=True)
    X_tr_cat = ohe.fit_transform(tr_df[cat_cols].fillna("__missing__").astype(str))
    X_va_cat = ohe.transform(va_df[cat_cols].fillna("__missing__").astype(str))
    X_te_cat = ohe.transform(te_df[cat_cols].fillna("__missing__").astype(str))

    # 3. 数值特征标准化
    num_cols = [
        "rating_num", "has_rating", "cat_depth",
        "name_clean_len", "name_clean_words", "desc_clean_len", "desc_clean_words",
        "name_digit_cnt", "specs_kv_count", "has_brand",
        "num_pack_of", "num_weight_g", "num_has_warranty", "num_has_certification",
    ]
    tr_num = tr_df[num_cols].copy()
    va_num = va_df[num_cols].copy()
    te_num = te_df[num_cols].copy()

    # 对长尾数值特征追加 log1p 版本
    for df_part in (tr_num, va_num, te_num):
        df_part["log_pack_of"] = np.log1p(df_part["num_pack_of"].clip(lower=0))
        df_part["log_weight_g"] = np.log1p(df_part["num_weight_g"].clip(lower=0))
        df_part["log_desc_len"] = np.log1p(df_part["desc_clean_len"].clip(lower=0))
        
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_tr_num = csr_matrix(scaler.fit_transform(imputer.fit_transform(tr_num)))
    X_va_num = csr_matrix(scaler.transform(imputer.transform(va_num)))
    X_te_num = csr_matrix(scaler.transform(imputer.transform(te_num)))

    X_tr = hstack([X_tr_name, X_tr_desc, X_tr_spec, X_tr_cat, X_tr_num]).tocsr()
    X_va = hstack([X_va_name, X_va_desc, X_va_spec, X_va_cat, X_va_num]).tocsr()
    X_te = hstack([X_te_name, X_te_desc, X_te_spec, X_te_cat, X_te_num]).tocsr()
    return X_tr, X_va, X_te


def main():
    logger = get_logger("ridge_baseline", log_dir=LOGS_DIR, log_filename="04_ridge_baseline.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("========== 加载清洗后的数据 ==========")
    train_df = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_df = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    y_raw = train_df["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    # 创建并保存全项目统一的 5-Fold 分层划分（基于 log1p(price) 分20桶）
    folds_path = OUTPUTS_DIR / "folds.npy"
    if folds_path.exists():
        folds = np.load(folds_path)
        logger.info(f"已加载固定 5-Fold 划分: {folds_path}")
    else:
        bins = pd.qcut(y_log, q=20, labels=False, duplicates="drop")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = np.zeros(len(train_df), dtype=np.int32)
        for fold, (_, val_idx) in enumerate(skf.split(train_df, bins)):
            folds[val_idx] = fold
        np.save(folds_path, folds)
        logger.info(f"已生成并保存固定 5-Fold 划分: {folds_path}")

    # 先构建一次 5 折稀疏特征缓存（内存占用极小，方便快速对比多个 alpha 和 Loss）
    logger.info("========== 构建 5-Fold 零泄露稀疏特征矩阵 ==========")
    fold_matrices = []
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        X_tr, X_va, X_te = build_fold_features(
            train_df.iloc[tr_idx], train_df.iloc[va_idx], test_df
        )
        fold_matrices.append((tr_idx, va_idx, X_tr, X_va, X_te))
        logger.info(f"  Fold {fold} 特征矩阵维度: Train={X_tr.shape}, Val={X_va.shape}, Test={X_te.shape}")

    # 实验 A：直接以原始 price 为目标训练 MSE（展示未做对数变换的局限）
    logger.info("========== 对比实验 A: 原始 price 目标 + MSE Loss (alpha=3.0) ==========")
    oof_raw_target = np.zeros(len(train_df), dtype=np.float64)
    for fold, (tr_idx, va_idx, X_tr, X_va, _) in enumerate(fold_matrices):
        model = Ridge(alpha=3.0, solver="lsqr", max_iter=1000, random_state=42)
        model.fit(X_tr, y_raw[tr_idx])
        pred = np.clip(model.predict(X_va), 1.0, None)
        oof_raw_target[va_idx] = pred
        logger.info(f"  [Raw Target] Fold {fold} RMSE: {rmse(y_raw[va_idx], pred):.4f}")
    raw_target_rmse = rmse(y_raw, oof_raw_target)
    logger.info(f"--> [实验 A 结论] 原始价格直接训练 5-Fold OOF RMSE = {raw_target_rmse:.4f}")

    # 实验 B：以 log1p(price) 为目标训练 MSE，并搜索最优正则化超参数 alpha
    logger.info("========== 对比实验 B: log1p(price) 目标 + MSE Loss + alpha 调参 ==========")
    alphas = [0.5, 1.0, 2.0, 5.0, 10.0]
    best_alpha = None
    best_rmse = 1e18
    best_oof = None
    best_test = None

    for alpha in alphas:
        oof_log_pred = np.zeros(len(train_df), dtype=np.float64)
        test_log_pred = np.zeros(len(test_df), dtype=np.float64)
        fold_scores = []

        for fold, (tr_idx, va_idx, X_tr, X_va, X_te) in enumerate(fold_matrices):
            model = Ridge(alpha=alpha, solver="lsqr", max_iter=1000, random_state=42)
            model.fit(X_tr, y_log[tr_idx])

            va_pred_log = np.clip(model.predict(X_va), 0.0, 14.0)
            te_pred_log = np.clip(model.predict(X_te), 0.0, 14.0)

            oof_log_pred[va_idx] = np.expm1(va_pred_log)
            test_log_pred += np.expm1(te_pred_log) / 5.0

            f_rmse = rmse(y_raw[va_idx], oof_log_pred[va_idx])
            fold_scores.append(f_rmse)

        cv_rmse = rmse(y_raw, oof_log_pred)
        cv_log_rmse = rmse(y_log, np.log1p(np.clip(oof_log_pred, 0, None)))
        logger.info(
            f"  [alpha={alpha:4.1f}] 5-Fold OOF RMSE = {cv_rmse:.4f} (log-RMSE={cv_log_rmse:.5f}) "
            f"| 各折={[round(s, 1) for s in fold_scores]}"
        )

        if cv_rmse < best_rmse:
            best_rmse = cv_rmse
            best_alpha = alpha
            best_oof = oof_log_pred.copy()
            best_test = test_log_pred.copy()

    logger.info("========== Ridge Baseline 实验汇总 ==========")
    logger.info(f"实验 A (直接预测原始 price) OOF RMSE : {raw_target_rmse:.4f}")
    logger.info(f"实验 B (log1p 变换, alpha={best_alpha}) OOF RMSE : {best_rmse:.4f}")
    logger.info(f"对数变换带来的 RMSE 净提升: {raw_target_rmse - best_rmse:.4f}")

    # 保存 OOF 与测试集预测（供后续多模型融合使用）
    np.save(OUTPUTS_DIR / "oof_ridge.npy", best_oof)
    np.save(OUTPUTS_DIR / "test_ridge.npy", best_test)

    # 生成首次 Kaggle 补交文件并严格自检
    sub = pd.DataFrame({"id": test_df["id"].values, "price": best_test})
    sub_path = SUB_DIR / "sub_01_ridge_baseline.csv"
    sub.to_csv(sub_path, index=False)

    logger.info(f"已生成提交文件: {sub_path}")
    logger.info(f"提交文件体检 -> 行数: {len(sub)}, NaN数: {sub.isna().sum().sum()}, 预测价格范围: {sub['price'].min():.2f} ~ {sub['price'].max():.2f}")
    logger.info("========== Ridge Baseline 完成 ==========")


if __name__ == "__main__":
    main()