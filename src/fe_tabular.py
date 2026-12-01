import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder


def _extract_leading_float(series: pd.Series) -> np.ndarray:
    ext = series.fillna("").astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(ext, errors="coerce").values.astype(np.float32)


def _extract_max_reasonable_num(series: pd.Series) -> np.ndarray:
    def _max_num(s):
        nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", str(s))]
        nums = [n for n in nums if n <= 50000]
        return max(nums) if nums else 0.0

    return series.fillna("").apply(_max_num).values.astype(np.float32)


def add_static_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加不依赖任何目标值或统计分布的静态行级特征（完全无泄露）"""
    out = df.copy()

    # 1. 从 name_clean 提取首词与前两词（弥补缺失的奢侈品品牌）
    words_series = out["name_clean"].fillna("").astype(str).str.lower().str.findall(r"[a-z0-9]+")
    out["name_first_word"] = words_series.apply(lambda ws: ws[0] if len(ws) >= 1 else "__missing__")
    out["name_first_2words"] = words_series.apply(
        lambda ws: "_".join(ws[:2]) if len(ws) >= 2 else (ws[0] if ws else "__missing__")
    )

    # 2. 解析 specs 中的长宽高数值与对数数值特征
    for dim_col in ["spec_width", "spec_height", "spec_length"]:
        if dim_col in out.columns:
            out[f"num_{dim_col}"] = _extract_leading_float(out[dim_col])
        else:
            out[f"num_{dim_col}"] = np.nan

    out["num_log_pack_of"] = np.log1p(out["num_pack_of"].clip(lower=0)).astype(np.float32)
    out["num_log_weight_g"] = np.log1p(out["num_weight_g"].clip(lower=0)).astype(np.float32)
    out["num_name_max_val"] = np.log1p(_extract_max_reasonable_num(out["name_clean"])).astype(np.float32)

    # 3. 领域高/低价强信号关键词统计
    combined_lower = (
        out["name_clean"].fillna("") + " " + out["specs_text"].fillna("") + " " + out["category_clean"].fillna("")
    ).str.lower()

    kw_patterns = {
        "kw_luxury_watch": r"\b(breitling|cartier|tag heuer|rolex|omega|tissot|rado|longines|seiko|citizen|chronograph|automatic|swiss)\b",
        "kw_precious_metal": r"\b(gold|diamond|platinum|solitaire|24k|22k|18k|14k|sterling|carat|karat|hallmark|precious)\b",
        "kw_artificial_jewel": r"\b(artificial|imitation|alloy|brass|gold plated|silver plated|fashion jewellery)\b",
        "kw_big_item": r"\b(sofa|sectional|laptop|macbook|iphone|ipad|dslr|refrigerator|washing machine|air conditioner|led tv|projector|mattress|teak|solid wood|planar magnetic)\b",
        "kw_premium_mat": r"\b(genuine leather|pure silk|cashmere|titanium|sapphire|stainless steel|ceramic|bamboo)\b",
        "kw_multipack": r"\b(pack of|set of|combo|pair of)\b",
    }
    for col_k, pat in kw_patterns.items():
        out[col_k] = combined_lower.str.count(pat).astype(np.int16)

    return out


def _smoothed_te_map(tr_series: pd.Series, tr_y: np.ndarray, global_mean: float, m: float = 10.0):
    tmp = pd.DataFrame({"k": tr_series.values, "y": tr_y})
    stats = tmp.groupby("k")["y"].agg(["count", "mean", "std"])
    stats["std"] = stats["std"].fillna(0.0)
    smoothed = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
    return smoothed.to_dict(), stats["std"].to_dict(), stats["count"].to_dict()


def build_fold_tabular_features(
    tr_raw_df: pd.DataFrame,
    va_raw_df: pd.DataFrame,
    te_raw_df: pd.DataFrame,
    y_tr_log: np.ndarray,
    seed: int = 42,
):
    """
    严格在单折内部构建全部树模型/表格模型特征，返回：
      X_tr, X_va, X_te (DataFrame), feature_groups (dict: 用于消融实验), cat_cols (list)
    """
    tr_df = tr_raw_df.reset_index(drop=True)
    va_df = va_raw_df.reset_index(drop=True)
    te_df = te_raw_df.reset_index(drop=True)

    # ---------- A. 基础数值特征 (Group 1) ----------
    base_num_cols = [
        "rating_num", "has_rating", "cat_depth",
        "name_clean_len", "name_clean_words", "desc_clean_len", "desc_clean_words",
        "name_digit_cnt", "specs_kv_count", "has_brand",
    ]

    # ---------- B. 领域与规格数值特征 (Group 3) ----------
    spec_num_cols = [
        "num_pack_of", "num_log_pack_of", "num_weight_g", "num_log_weight_g",
        "num_has_warranty", "num_has_certification",
        "num_spec_width", "num_spec_height", "num_spec_length", "num_name_max_val",
        "kw_luxury_watch", "kw_precious_metal", "kw_artificial_jewel",
        "kw_big_item", "kw_premium_mat", "kw_multipack",
    ]

    # ---------- C. 类别特征 Ordinal 编码 (Group 1 & Group 3) ----------
    base_cat_cols = ["cat_1", "cat_2", "cat_3", "cat_4", "cat_5", "cat_leaf", "brand_clean", "name_first_word", "name_first_2words"]
    spec_cat_cols = [c for c in tr_df.columns if c.startswith("spec_")]
    all_cat_cols = base_cat_cols + spec_cat_cols

    ord_enc = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1
    )
    # 整体 +1：让未知类别变为 0，已知类别为 1..K（非负连续整数，LightGBM 与 PyTorch Embedding 通用）
    tr_cat_arr = ord_enc.fit_transform(tr_df[all_cat_cols].fillna("__missing__").astype(str)).astype(np.int32) + 1
    va_cat_arr = ord_enc.transform(va_df[all_cat_cols].fillna("__missing__").astype(str)).astype(np.int32) + 1
    te_cat_arr = ord_enc.transform(te_df[all_cat_cols].fillna("__missing__").astype(str)).astype(np.int32) + 1

    tr_feat = pd.concat(
        [
            tr_df[base_num_cols + spec_num_cols].astype(np.float32),
            pd.DataFrame(tr_cat_arr, columns=[f"cat_id_{c}" for c in all_cat_cols]),
        ],
        axis=1,
    )
    va_feat = pd.concat(
        [
            va_df[base_num_cols + spec_num_cols].astype(np.float32),
            pd.DataFrame(va_cat_arr, columns=[f"cat_id_{c}" for c in all_cat_cols]),
        ],
        axis=1,
    )
    te_feat = pd.concat(
        [
            te_df[base_num_cols + spec_num_cols].astype(np.float32),
            pd.DataFrame(te_cat_arr, columns=[f"cat_id_{c}" for c in all_cat_cols]),
        ],
        axis=1,
    )

    cat_id_base_cols = [f"cat_id_{c}" for c in base_cat_cols]
    cat_id_spec_cols = [f"cat_id_{c}" for c in spec_cat_cols]

    # ---------- D. 多域文本 TF-IDF + SVD 稠密向量 (Group 2 & Group 3) ----------
    svd_configs = [
        ("name", "name_clean", 40, (1, 2), 2),
        ("desc", "desc_clean", 40, (1, 2), 3),
        ("spec", "specs_text", 24, (1, 2), 2),
    ]
    svd_text_cols = []
    svd_spec_cols = []

    for tag, text_col, n_comp, ngram, min_df in svd_configs:
        vec = TfidfVectorizer(
            ngram_range=ngram, max_features=30000, min_df=min_df, sublinear_tf=True
        )
        tr_tfidf = vec.fit_transform(tr_df[text_col].fillna(""))
        va_tfidf = vec.transform(va_df[text_col].fillna(""))
        te_tfidf = vec.transform(te_df[text_col].fillna(""))

        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        tr_svd = svd.fit_transform(tr_tfidf).astype(np.float32)
        va_svd = svd.transform(va_tfidf).astype(np.float32)
        te_svd = svd.transform(te_tfidf).astype(np.float32)

        cols = [f"svd_{tag}_{i}" for i in range(n_comp)]
        for i, cname in enumerate(cols):
            tr_feat[cname] = tr_svd[:, i]
            va_feat[cname] = va_svd[:, i]
            te_feat[cname] = te_svd[:, i]

        if tag in ("name", "desc"):
            svd_text_cols.extend(cols)
        else:
            svd_spec_cols.extend(cols)

    # ---------- E. 嵌套防泄露目标编码 + 频次与交互聚合特征 (Group 4) ----------
    te_cols = [
        "brand_clean", "name_first_word", "cat_1", "cat_2", "cat_3", "cat_leaf",
        "spec_type", "spec_ideal_for", "spec_material", "spec_base_material",
        "spec_precious_artificial_jewellery", "spec_fabric",
    ]
    te_cols = [c for c in te_cols if c in tr_df.columns]

    global_mean = float(np.mean(y_tr_log))
    inner_kf = KFold(n_splits=4, shuffle=True, random_state=seed)
    te_agg_cols = []

    for col in te_cols:
        tr_s = tr_df[col].fillna("__missing__").astype(str)
        va_s = va_df[col].fillna("__missing__").astype(str)
        te_s = te_df[col].fillna("__missing__").astype(str)

        # 1. 嵌套子折计算训练集的 OOF 目标编码（防过拟合）
        tr_te_mean = np.full(len(tr_df), global_mean, dtype=np.float32)
        tr_te_std = np.zeros(len(tr_df), dtype=np.float32)
        for in_tr, in_va in inner_kf.split(tr_df):
            m_map, s_map, _ = _smoothed_te_map(tr_s.iloc[in_tr], y_tr_log[in_tr], global_mean, m=10.0)
            tr_te_mean[in_va] = tr_s.iloc[in_va].map(m_map).fillna(global_mean).values.astype(np.float32)
            tr_te_std[in_va] = tr_s.iloc[in_va].map(s_map).fillna(0.0).values.astype(np.float32)

        # 2. 用完整训练集计算验证集与测试集的目标编码及频次
        full_m_map, full_s_map, full_cnt_map = _smoothed_te_map(tr_s, y_tr_log, global_mean, m=10.0)

        mean_name = f"te_mean_{col}"
        std_name = f"te_std_{col}"
        freq_name = f"freq_{col}"

        tr_feat[mean_name] = tr_te_mean
        va_feat[mean_name] = va_s.map(full_m_map).fillna(global_mean).values.astype(np.float32)
        te_feat[mean_name] = te_s.map(full_m_map).fillna(global_mean).values.astype(np.float32)

        tr_feat[std_name] = tr_te_std
        va_feat[std_name] = va_s.map(full_s_map).fillna(0.0).values.astype(np.float32)
        te_feat[std_name] = te_s.map(full_s_map).fillna(0.0).values.astype(np.float32)

        tr_feat[freq_name] = tr_s.map(full_cnt_map).fillna(0).values.astype(np.float32)
        va_feat[freq_name] = va_s.map(full_cnt_map).fillna(0).values.astype(np.float32)
        te_feat[freq_name] = te_s.map(full_cnt_map).fillna(0).values.astype(np.float32)

        te_agg_cols.extend([mean_name, std_name, freq_name])

    # 交互聚合特征：品牌与所属二级类目的均价溢价差、评分偏差
    for f_df in (tr_feat, va_feat, te_feat):
        f_df["inter_brand_minus_cat2"] = (f_df["te_mean_brand_clean"] - f_df["te_mean_cat_2"]).astype(np.float32)
        f_df["inter_leaf_minus_cat1"] = (f_df["te_mean_cat_leaf"] - f_df["te_mean_cat_1"]).astype(np.float32)
        f_df["inter_pack_x_catleaf"] = (f_df["num_log_pack_of"] + f_df["te_mean_cat_leaf"]).astype(np.float32)

    cat2_rating_map = tr_df.groupby("cat_2")["rating_num"].mean().to_dict()
    global_rating = float(tr_df["rating_num"].mean())
    for raw_d, f_df in ((tr_df, tr_feat), (va_df, va_feat), (te_df, te_feat)):
        c2_r = raw_d["cat_2"].map(cat2_rating_map).fillna(global_rating).astype(np.float32)
        f_df["inter_rating_diff_cat2"] = (raw_d["rating_num"].fillna(c2_r) - c2_r).astype(np.float32)

    te_agg_cols.extend([
        "inter_brand_minus_cat2", "inter_leaf_minus_cat1",
        "inter_pack_x_catleaf", "inter_rating_diff_cat2",
    ])

    feature_groups = {
        "g1_base": base_num_cols + cat_id_base_cols,
        "g2_text_svd": svd_text_cols,
        "g3_specs": spec_num_cols + cat_id_spec_cols + svd_spec_cols,
        "g4_te_inter": te_agg_cols,
    }
    all_cat_id_cols = cat_id_base_cols + cat_id_spec_cols
    return tr_feat, va_feat, te_feat, feature_groups, all_cat_id_cols