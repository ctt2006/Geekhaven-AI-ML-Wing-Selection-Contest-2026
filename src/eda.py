import ast
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 确保能导入同目录下的 utils_log
SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils_log import get_logger

# 统一路径配置（对应你的 experiment 目录）
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

# 配置 matplotlib 支持中文与负号正常显示（Windows 环境）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def safe_parse_specs(val):
    """尝试多种方式解析 specs 字段，返回 (状态, 解析后字典或None)"""
    if pd.isna(val) or str(val).strip() == "":
        return "empty", None
    s = str(val).strip()
    # 1. 尝试标准 JSON
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return "json_ok", obj
        return "not_dict", None
    except Exception:
        pass
    # 2. 尝试 Python 字面量（处理单引号等类 JSON 格式）
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, dict):
            return "ast_ok", obj
        return "not_dict", None
    except Exception:
        return "parse_fail", None


def main():
    logger = get_logger("eda", log_dir=LOGS_DIR, log_filename="01_eda.log")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("========== 开始加载数据集 ==========")
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    sub_path = DATA_DIR / "sample_submission.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sub = pd.read_csv(sub_path)

    logger.info(f"train.csv 维度: {train.shape[0]} 行 x {train.shape[1]} 列")
    logger.info(f"test.csv  维度: {test.shape[0]} 行 x {test.shape[1]} 列")
    logger.info(f"sample_submission.csv 维度: {sub.shape[0]} 行 x {sub.shape[1]} 列")
    logger.info(f"train 所有列名: {train.columns.tolist()}")
    logger.info(f"test  所有列名: {test.columns.tolist()}")
    logger.info(f"sample_submission 列名: {sub.columns.tolist()}")
    logger.info(f"sample_submission 前3行:\n{sub.head(3).to_string(index=False)}")

    # 1. ID 与对齐检查
    if "id" in train.columns and "id" in test.columns:
        logger.info(f"train id 唯一值数: {train['id'].nunique()} / {len(train)}")
        logger.info(f"test  id 唯一值数: {test['id'].nunique()} / {len(test)}")
        overlap_id = len(set(train["id"]).intersection(set(test["id"])))
        logger.info(f"train 与 test 重叠 id 数: {overlap_id}")
        if "id" in sub.columns:
            if len(test) == len(sub):
                id_aligned = bool((test["id"].values == sub["id"].values).all())
                logger.info(f"test.id 与 sample_submission.id 顺序完全一致: {id_aligned}")
            else:
                logger.warning(f"test({len(test)}) 与 sample_submission({len(sub)}) 行数不一致！")

    # 2. 缺失值统计
    logger.info("========== 缺失值统计 ==========")
    missing_rows = []
    for col in train.columns:
        tr_miss = train[col].isna().sum()
        tr_pct = tr_miss / len(train) * 100
        if col in test.columns:
            te_miss = test[col].isna().sum()
            te_pct = te_miss / len(test) * 100
        else:
            te_miss, te_pct = -1, -1.0
        logger.info(
            f"字段 [{col}] ({train[col].dtype}) -> "
            f"Train缺失: {tr_miss} ({tr_pct:.2f}%) | Test缺失: {te_miss} ({te_pct:.2f}%)"
        )
        missing_rows.append({"column": col, "train_missing_pct": tr_pct, "test_missing_pct": max(te_pct, 0)})

    # 绘制缺失率对比图
    miss_df = pd.DataFrame(missing_rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(miss_df))
    width = 0.35
    ax.bar(x - width / 2, miss_df["train_missing_pct"], width, label="Train")
    ax.bar(x + width / 2, miss_df["test_missing_pct"], width, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(miss_df["column"], rotation=25, ha="right")
    ax.set_ylabel("Missing Percentage (%)")
    ax.set_title("Missing Value Percentage by Column (Train vs Test)")
    ax.legend()
    plt.tight_layout()
    miss_fig_path = OUTPUTS_DIR / "eda_missing_rate.png"
    plt.savefig(miss_fig_path, dpi=200)
    plt.close()
    logger.info(f"已保存缺失率图: {miss_fig_path}")

    # 3. 目标变量 price 深度分析
    if "price" in train.columns:
        logger.info("========== 目标变量 price 分布统计 ==========")
        p = train["price"]
        logger.info(f"price 非空数量: {p.notna().sum()}, <=0 数量: {(p <= 0).sum()}")
        quantiles = p.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99, 1.0])
        for q_idx, q_val in quantiles.items():
            logger.info(f"  分位数 {q_idx*100:5.1f}% : {q_val:.4f}")
        logger.info(
            f"  均值: {p.mean():.4f}, 标准差: {p.std():.4f}, 偏度(Skewness): {p.skew():.4f}"
        )

        valid_p = p[p > 0].dropna()
        log_p = np.log1p(valid_p)
        logger.info(
            f"log1p(price) -> 均值: {log_p.mean():.4f}, 标准差: {log_p.std():.4f}, 偏度(Skewness): {log_p.skew():.4f}"
        )

        # 绘制原始分布 vs log1p 分布
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        p_clip = valid_p[valid_p <= valid_p.quantile(0.99)]
        sns.histplot(p_clip, bins=50, kde=True, ax=axes[0], color="#4C72B0")
        axes[0].set_title("Raw Price Distribution (Clipped at 99th Percentile)")
        axes[0].set_xlabel("price")

        sns.histplot(log_p, bins=50, kde=True, ax=axes[1], color="#55A868")
        axes[1].set_title("Log-Transformed Price Distribution: log1p(price)")
        axes[1].set_xlabel("log1p(price)")

        plt.tight_layout()
        price_fig_path = OUTPUTS_DIR / "eda_price_distribution.png"
        plt.savefig(price_fig_path, dpi=200)
        plt.close()
        logger.info(f"已保存价格分布对比图: {price_fig_path}")

    # 4. 各重点特征深入探查
    logger.info("========== 重点字段结构探查 ==========")

    # 4.1 rating
    if "rating" in train.columns:
        tr_num = pd.to_numeric(train["rating"], errors="coerce")
        te_num = pd.to_numeric(test["rating"], errors="coerce")
        tr_bad = train.loc[train["rating"].notna() & tr_num.isna(), "rating"].value_counts().head(10)
        te_bad = test.loc[test["rating"].notna() & te_num.isna(), "rating"].value_counts().head(10)
        logger.info(f"[rating] Train 数值范围: {tr_num.min()} ~ {tr_num.max()}, 均值: {tr_num.mean():.3f}")
        logger.info(f"[rating] Train 非数字字符串取值 Top10: {tr_bad.to_dict()}")
        logger.info(f"[rating] Test  非数字字符串取值 Top10: {te_bad.to_dict()}")

    # 4.2 category
    if "category" in train.columns:
        tr_cat = train["category"].dropna().astype(str)
        te_cat = test["category"].dropna().astype(str)
        tr_depths = tr_cat.apply(lambda x: len(x.split(">")))
        logger.info(f"[category] Train 唯一完整类目数: {tr_cat.nunique()} | Test: {te_cat.nunique()}")
        logger.info(f"[category] Train 层级深度分布: {tr_depths.value_counts().to_dict()}")
        overlap_cat = len(set(tr_cat).intersection(set(te_cat))) / max(te_cat.nunique(), 1) * 100
        logger.info(f"[category] Test 完整类目在 Train 中出现过的比例: {overlap_cat:.2f}%")
        logger.info(f"[category] 样例 Top5: {tr_cat.value_counts().head(5).to_dict()}")

    # 4.3 brand
    if "brand" in train.columns:
        tr_b_raw = train["brand"].dropna().astype(str)
        te_b_raw = test["brand"].dropna().astype(str)
        tr_b_norm = tr_b_raw.str.strip().str.lower()
        te_b_norm = te_b_raw.str.strip().str.lower()
        logger.info(
            f"[brand] 原始唯一数 Train/Test: {tr_b_raw.nunique()} / {te_b_raw.nunique()} | "
            f"小写去空格后 Train/Test: {tr_b_norm.nunique()} / {te_b_norm.nunique()}"
        )
        overlap_b = len(set(tr_b_norm).intersection(set(te_b_norm))) / max(te_b_norm.nunique(), 1) * 100
        logger.info(f"[brand] Test 规范化品牌在 Train 中的覆盖率: {overlap_b:.2f}%")
        logger.info(f"[brand] Top10 品牌: {tr_b_norm.value_counts().head(10).to_dict()}")

    # 4.4 description 与其他潜在列
    known_cols = {"id", "price", "rating", "category", "brand", "specs"}
    text_candidates = [c for c in train.columns if c not in known_cols]
    for col in text_candidates:
        s = train[col].dropna().astype(str)
        char_lens = s.str.len()
        word_lens = s.str.split().str.len()
        logger.info(
            f"[文本/其他列: {col}] 唯一值数: {s.nunique()} | "
            f"字符长度 中位数/95%: {char_lens.median():.0f} / {char_lens.quantile(0.95):.0f} | "
            f"词数 中位数/95%: {word_lens.median():.0f} / {word_lens.quantile(0.95):.0f}"
        )
        samples = [x[:120].replace("\n", " ") for x in s.head(3).tolist()]
        logger.info(f"  前3条截断样例: {samples}")

    # 4.5 specs 深度解析测试
    if "specs" in train.columns:
        logger.info("========== specs 字段解析测试 ==========")
        status_counter = Counter()
        key_counter = Counter()
        spec_len_list = []

        for val in train["specs"]:
            st, obj = safe_parse_specs(val)
            status_counter[st] += 1
            if obj is not None:
                spec_len_list.append(len(obj))
                for k in obj.keys():
                    key_counter[str(k).strip().lower()] += 1

        logger.info(f"[specs] Train 解析状态统计: {dict(status_counter)}")
        if spec_len_list:
            logger.info(
                f"[specs] 每条商品含 Key 数量 -> 均值: {np.mean(spec_len_list):.2f}, "
                f"中位数: {np.median(spec_len_list):.0f}, 最大: {np.max(spec_len_list)}"
            )
        logger.info(f"[specs] 高频 Key Top 25: {key_counter.most_common(25)}")

        te_status = Counter(safe_parse_specs(v)[0] for v in test["specs"])
        logger.info(f"[specs] Test 解析状态统计: {dict(te_status)}")

        raw_samples = [str(x)[:200].replace("\n", " ") for x in train["specs"].dropna().head(3)]
        for idx, rs in enumerate(raw_samples, 1):
            logger.info(f"[specs] 原始样例 {idx}: {rs}")

    logger.info("========== EDA 数据探查完成 ==========")


if __name__ == "__main__":
    main()