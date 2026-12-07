import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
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


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    return f"{m}m{s:02d}s" if m > 0 else f"{s}s"


def build_fold_features_v2(tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame):
    # 1. 词级 + 新增字符级子词 TF-IDF（捕捉商品型号与材质词根）
    tfidf_name = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=2, sublinear_tf=True, dtype=np.float32)
    tfidf_name_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=18000, min_df=3, sublinear_tf=True, dtype=np.float32)
    tfidf_desc = TfidfVectorizer(ngram_range=(1, 2), max_features=45000, min_df=3, sublinear_tf=True, dtype=np.float32)
    tfidf_spec = TfidfVectorizer(ngram_range=(1, 2), max_features=18000, min_df=2, sublinear_tf=True, dtype=np.float32)

    X_tr_n = tfidf_name.fit_transform(tr_df["name_clean"].fillna(""))
    X_va_n = tfidf_name.transform(va_df["name_clean"].fillna(""))
    X_te_n = tfidf_name.transform(te_df["name_clean"].fillna(""))

    X_tr_nc = tfidf_name_char.fit_transform(tr_df["name_clean"].fillna(""))
    X_va_nc = tfidf_name_char.transform(va_df["name_clean"].fillna(""))
    X_te_nc = tfidf_name_char.transform(te_df["name_clean"].fillna(""))

    X_tr_d = tfidf_desc.fit_transform(tr_df["desc_clean"].fillna(""))
    X_va_d = tfidf_desc.transform(va_df["desc_clean"].fillna(""))
    X_te_d = tfidf_desc.transform(te_df["desc_clean"].fillna(""))

    X_tr_s = tfidf_spec.fit_transform(tr_df["specs_text"].fillna(""))
    X_va_s = tfidf_spec.transform(va_df["specs_text"].fillna(""))
    X_te_s = tfidf_spec.transform(te_df["specs_text"].fillna(""))

    # 2. 类别编码
    cat_cols = ["cat_1", "cat_2", "cat_3", "cat_4", "cat_5", "cat_leaf", "brand_clean"]
    cat_cols += [c for c in tr_df.columns if c.startswith("spec_")]

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=True, dtype=np.float32)
    X_tr_cat = ohe.fit_transform(tr_df[cat_cols].fillna("__missing__").astype(str))
    X_va_cat = ohe.transform(va_df[cat_cols].fillna("__missing__").astype(str))
    X_te_cat = ohe.transform(te_df[cat_cols].fillna("__missing__").astype(str))

    # 3. 数值特征
    num_cols = [
        "rating_num", "has_rating", "cat_depth",
        "name_clean_len", "name_clean_words", "desc_clean_len", "desc_clean_words",
        "name_digit_cnt", "specs_kv_count", "has_brand",
        "num_pack_of", "num_weight_g", "num_has_warranty", "num_has_certification",
    ]
    tr_num, va_num, te_num = tr_df[num_cols].copy(), va_df[num_cols].copy(), te_df[num_cols].copy()
    for d in (tr_num, va_num, te_num):
        d["log_pack_of"] = np.log1p(d["num_pack_of"].clip(lower=0))
        d["log_weight_g"] = np.log1p(d["num_weight_g"].clip(lower=0))
        d["log_desc_len"] = np.log1p(d["desc_clean_len"].clip(lower=0))

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_num = csr_matrix(scaler.fit_transform(imputer.fit_transform(tr_num)).astype(np.float32))
    X_va_num = csr_matrix(scaler.transform(imputer.transform(va_num)).astype(np.float32))
    X_te_num = csr_matrix(scaler.transform(imputer.transform(te_num)).astype(np.float32))

    X_tr = hstack([X_tr_n, X_tr_nc, X_tr_d, X_tr_s, X_tr_cat, X_tr_num]).tocsr()
    X_va = hstack([X_va_n, X_va_nc, X_va_d, X_va_s, X_va_cat, X_va_num]).tocsr()
    X_te = hstack([X_te_n, X_te_nc, X_te_d, X_te_s, X_te_cat, X_te_num]).tocsr()
    return X_tr, X_va, X_te


def main():
    logger = get_logger("tune_ridge", log_dir=LOGS_DIR, log_filename="13_tune_ridge.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_df = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_df["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0

    logger.info("========== 1. 构建 Ridge v2 稀疏特征 (新增字符级 n-gram) ==========")
    fold_matrices = []
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        X_tr, X_va, X_te = build_fold_features_v2(train_df.iloc[tr_idx], train_df.iloc[va_idx], test_df)
        fold_matrices.append((tr_idx, va_idx, X_tr, X_va, X_te))
        logger.info(f"  Fold {f} 维度: {X_tr.shape}")

    logger.info("========== 2. Ridge 小 alpha 区间快速调参 ==========")
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    best_alpha, best_rmse = None, 1e18
    best_oof, best_test = None, None
    t0 = time.time()

    for idx, alpha in enumerate(alphas, 1):
        oof_p = np.zeros(len(train_df), dtype=np.float64)
        test_p = np.zeros(len(test_df), dtype=np.float64)
        for tr_idx, va_idx, X_tr, X_va, X_te in fold_matrices:
            m = Ridge(alpha=alpha, solver="lsqr", max_iter=1000, random_state=42)
            m.fit(X_tr, y_log[tr_idx])
            oof_p[va_idx] = np.expm1(np.clip(m.predict(X_va), 0.0, 14.0))
            test_p += np.expm1(np.clip(m.predict(X_te), 0.0, 14.0)) / 5.0

        s_all = rmse(y_raw, oof_p)
        s_f14 = rmse(y_raw[mask_no_f0], oof_p[mask_no_f0])
        s_log = rmse(y_log, np.log1p(oof_p))
        elapsed = time.time() - t0
        eta = elapsed / idx * (len(alphas) - idx)
        logger.info(
            f"  [进度 {idx}/{len(alphas)} ({idx/len(alphas)*100:5.1f}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"alpha={alpha:4.2f} -> Log-RMSE={s_log:.5f} | Raw-All={s_all:.2f} | Raw-Fold1~4={s_f14:.2f}"
        )
        if s_all < best_rmse:
            best_rmse = s_all
            best_alpha = alpha
            best_oof = oof_p.copy()
            best_test = test_p.copy()

    logger.info(f"========== Ridge v2 调参汇总 (旧版最好 Raw-All=5465.80) ==========")
    logger.info(f"最优 alpha={best_alpha} | Log-RMSE={rmse(y_log, np.log1p(best_oof)):.5f} | Raw-All={best_rmse:.2f} | Raw-Fold1~4={rmse(y_raw[mask_no_f0], best_oof[mask_no_f0]):.2f}")

    np.save(OUTPUTS_DIR / "oof_ridge_v2.npy", best_oof)
    np.save(OUTPUTS_DIR / "test_ridge_v2.npy", best_test)
    sub_path = SUB_DIR / "sub_14_ridge_v2.csv"
    pd.DataFrame({"id": test_df["id"].values, "price": best_test}).to_csv(sub_path, index=False)
    logger.info(f"已保存提交文件: {sub_path} | 预测范围: {best_test.min():.2f} ~ {best_test.max():.2f}")


if __name__ == "__main__":
    main()