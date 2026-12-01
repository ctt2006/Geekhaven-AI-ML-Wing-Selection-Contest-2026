import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils_log import get_logger

DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

# 标准英文字母频率（用于无监督自动判定凯撒加密最佳偏移量）
EN_LETTER_FREQ = {
    "e": 0.1270, "t": 0.0906, "a": 0.0817, "o": 0.0751, "i": 0.0697,
    "n": 0.0675, "s": 0.0633, "h": 0.0609, "r": 0.0599, "d": 0.0425,
    "l": 0.0403, "c": 0.0278, "u": 0.0276, "m": 0.0241, "w": 0.0236,
    "f": 0.0223, "g": 0.0202, "y": 0.0197, "p": 0.0193, "b": 0.0149,
    "v": 0.0098, "k": 0.0077, "j": 0.0015, "x": 0.0015, "q": 0.0010,
    "z": 0.0007,
}
EN_LOG_PROB = {k: np.log(v) for k, v in EN_LETTER_FREQ.items()}
COMMON_EN_WORDS = {
    "the", "and", "of", "for", "with", "in", "on", "to", "is", "by", "from", "at",
    "set", "pack", "men", "mens", "women", "womens", "girl", "girls", "boy", "boys",
    "kids", "black", "white", "blue", "red", "green", "pink", "cotton", "leather",
    "shirt", "watch", "watches", "shoe", "shoes", "cover", "case", "bag", "box",
    "new", "price", "key", "features", "buy", "online", "genuine", "products",
    "free", "shipping", "cash", "delivery", "rs", "flipkart", "com", "size",
    "color", "design", "style", "quality", "best", "high", "gold", "silver",
    "ring", "rings", "necklace", "bracelet", "wrist", "printed", "solid",
    "casual", "formal", "panties", "panty", "shapewear", "headset", "wired",
    "pouch", "plastic", "pencil", "plant", "container", "this", "your", "are",
}

# 预先构建 0~25 全部偏移量的 str.translate 映射表（C 级别极速替换）
LOWER = string.ascii_lowercase
UPPER = string.ascii_uppercase
SHIFT_TABLES = {}
for s in range(26):
    # shift = -s 表示往前退 s 位解密
    trans_lower = LOWER[-s:] + LOWER[:-s] if s > 0 else LOWER
    trans_upper = UPPER[-s:] + UPPER[:-s] if s > 0 else UPPER
    SHIFT_TABLES[s] = str.maketrans(LOWER + UPPER, trans_lower + trans_upper)


def is_noise_token(tok: str) -> bool:
    """识别随机插入的字母数字干扰串（加入 switches>=2 保护连写规格词如 1080pHD, 64GBBlack）"""
    if not (6 <= len(tok) <= 14) or not tok.isalnum():
        return False
    has_digit = any(c.isdigit() for c in tok)
    has_lower = any(c.islower() for c in tok)
    has_upper = any(c.isupper() for c in tok)
    cases = [c.isupper() for c in tok if c.isalpha()]
    switches = sum(1 for i in range(1, len(cases)) if cases[i] != cases[i - 1])

    if has_digit and has_lower and has_upper and switches >= 2:
        return True
    if not has_digit and has_lower and has_upper:
        if tok[0].islower() and switches >= 3:
            return True
        if switches >= 4:
            return True
    return False


def score_english(text: str) -> float:
    """对候选解密文本计算英文可读性综合得分"""
    sample = text[:250].lower()
    letters = [c for c in sample if "a" <= c <= "z"]
    if len(letters) < 4:
        return -10.0
    char_score = sum(EN_LOG_PROB[c] for c in letters) / len(letters)
    words = re.findall(r"[a-z]+", sample)
    word_bonus = 0.0
    if words:
        hits = sum(1 for w in words if w in COMMON_EN_WORDS)
        word_bonus = (hits / len(words)) * 2.5
    return char_score + word_bonus


def decode_chunk(chunk: str) -> tuple[str, float]:
    """对单个文本块自动搜寻最佳凯撒解密偏移量"""
    chunk = chunk.strip()
    if not chunk:
        return "", -999.0
    alpha_cnt = sum(1 for c in chunk[:200] if c.isalpha())
    if alpha_cnt < 4:
        return chunk, 0.0

    best_s = 0
    best_score = -1e9
    # 优先测试高频偏移量 3, 4, 5, 0, 6, 7... 其余全部覆盖
    for s in [3, 4, 5, 0, 6, 7, 8, 9, 1, 2] + list(range(10, 26)):
        cand = chunk[:250].translate(SHIFT_TABLES[s])
        sc = score_english(cand)
        if sc > best_score:
            best_score = sc
            best_s = s
        # 若常见偏移量已达到极高英文可信度，可提前结束搜索以加速
        if s in (3, 4, 5, 0) and sc > -2.35:
            break

    decoded = chunk.translate(SHIFT_TABLES[best_s])
    return decoded, best_score


def clean_obfuscated_text(raw_text: str, mode: str = "name") -> str:
    """
    先按随机干扰串切分文本，再对各块自适应解密并去重。
    mode='name': 优先挑选最完整、英文可读性最高的干净商品标题副本；
    mode='desc': 对各解密块去重后拼接成完整描述。
    """
    if pd.isna(raw_text) or not str(raw_text).strip():
        return ""

    # 切分空白符并剔除干扰 token，同时剥离黏连在词头的10位混合噪声前缀
    tokens = str(raw_text).strip().split()
    chunks = []
    cur = []
    for tok in tokens:
        if is_noise_token(tok):
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            continue
        # 处理类似 EhIR64JYMvSelfca 的黏连前缀
        m = re.match(r"^([A-Za-z0-9]{8,11})([A-Z][a-z]{2,}.*)$", tok)
        if m and is_noise_token(m.group(1)):
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            cur.append(m.group(2))
        else:
            cur.append(tok)
    if cur:
        chunks.append(" ".join(cur))

    if not chunks:
        return ""

    decoded_chunks = []
    for ch in chunks:
        dec, sc = decode_chunk(ch)
        if dec:
            decoded_chunks.append((dec, sc))

    if not decoded_chunks:
        return ""

    if mode == "name":
        # 对商品标题：挑出长度合理且得分最高的干净副本
        max_len = max(len(d) for d, _ in decoded_chunks)
        candidates = [(d, sc) for d, sc in decoded_chunks if len(d) >= max(8, 0.35 * max_len)]
        if not candidates:
            candidates = decoded_chunks
        best_dec, _ = max(candidates, key=lambda x: x[1])
        return re.sub(r"\s+", " ", best_dec).strip()
    else:
        # 对长描述：去重保留各有效段落
        seen = set()
        kept = []
        for dec, sc in decoded_chunks:
            sig = re.sub(r"[^a-z0-9]", "", dec[:60].lower())
            if sig and sig in seen:
                continue
            if sig:
                seen.add(sig)
            # 过滤掉纯乱码碎片
            if len(dec) >= 12 and sc > -3.6:
                kept.append(dec)
        if not kept:
            kept = [decoded_chunks[0][0]]
        return re.sub(r"\s+", " ", " ".join(kept)).strip()


def parse_ruby_specs(val) -> dict:
    """将 Ruby 哈希格式的 specs 解析为规范化 {小写key: value字符串} 字典"""
    if pd.isna(val) or str(val).strip() == "":
        return {}
    s = str(val).strip()
    s_json = re.sub(r'"\s*=>\s*', '": ', s)
    s_json = re.sub(r":\s*nil\b", ": null", s_json)
    items = []
    try:
        obj = json.loads(s_json)
        if isinstance(obj, dict) and "product_specification" in obj:
            raw_items = obj["product_specification"]
            if isinstance(raw_items, list):
                items = raw_items
            elif isinstance(raw_items, dict):
                items = [raw_items]
    except Exception:
        pairs = re.findall(
            r'"key"\s*=>\s*"((?:[^"\\]|\\.)*)"\s*,\s*"value"\s*=>\s*"((?:[^"\\]|\\.)*)"',
            s,
        )
        items = [{"key": k, "value": v} for k, v in pairs]

    out = {}
    extra_notes = []
    for it in items:
        if not isinstance(it, dict):
            continue
        k = it.get("key")
        v = it.get("value")
        if v is None:
            continue
        if isinstance(v, list):
            v_str = ", ".join(str(x) for x in v)
        else:
            v_str = str(v).strip()
        if not v_str:
            continue
        if k is None or str(k).strip() == "":
            extra_notes.append(v_str)
        else:
            out[str(k).strip().lower()] = v_str
    if extra_notes:
        out["_extra_note"] = " | ".join(extra_notes)
    return out


def extract_pack_of(spec_dict: dict, name_clean: str) -> float:
    """提取包装数量（如 Pack of 3），直接关系商品单价与总价倍率"""
    for k in ["pack of", "number of contents in sales package"]:
        if k in spec_dict:
            m = re.search(r"(\d+)", spec_dict[k])
            if m:
                val = int(m.group(1))
                if 1 <= val <= 500:
                    return float(val)
    m = re.search(r"\b(?:pack|set|combo)\s+of\s+(\d+)\b", name_clean.lower())
    if m:
        val = int(m.group(1))
        if 1 <= val <= 500:
            return float(val)
    return 1.0


def extract_weight_grams(spec_dict: dict) -> float:
    """从 specs['weight'] 中统一抽取以克(g)为单位的重量数值"""
    w_str = spec_dict.get("weight", "")
    if not w_str:
        return np.nan
    s = w_str.lower().strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kilogram|g|gm|gms|gram|grams|mg)\b", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    unit = m.group(2)
    if unit.startswith("k"):
        return num * 1000.0
    if unit == "mg":
        return num / 1000.0
    return num


def process_dataframe(df: pd.DataFrame, top_spec_keys: list[str], logger) -> pd.DataFrame:
    out = pd.DataFrame()
    out["id"] = df["id"].values
    if "price" in df.columns:
        out["price"] = df["price"].astype(np.float64).values

    # 1. rating 清洗
    out["rating_num"] = pd.to_numeric(df["rating"], errors="coerce").astype(np.float32)
    out["has_rating"] = out["rating_num"].notna().astype(np.int8)

    # 2. category 按 >> 拆分为最多 5 级 + 深度 + 最末级叶子节点
    cats_split = df["category"].fillna("").astype(str).apply(
        lambda x: [p.strip() for p in x.split(">>") if p.strip()]
    )
    out["cat_depth"] = cats_split.apply(len).astype(np.int8)
    out["cat_leaf"] = cats_split.apply(lambda xs: xs[-1] if xs else "__MISSING__")
    for lvl in range(1, 6):
        out[f"cat_{lvl}"] = cats_split.apply(lambda xs, i=lvl - 1: xs[i] if i < len(xs) else "__MISSING__")
    out["category_clean"] = cats_split.apply(lambda xs: " > ".join(xs))

    # 3. 文本解密（name 与 description）
    logger.info(f"正在自适应解密清洗 {len(df)} 条商品的 name 和 description ...")
    out["name_clean"] = [clean_obfuscated_text(x, mode="name") for x in df["name"]]
    out["desc_clean"] = [clean_obfuscated_text(x, mode="desc") for x in df["description"]]

    # 文本基础长度与数字统计特征
    out["name_raw_len"] = df["name"].fillna("").astype(str).str.len().astype(np.int32)
    out["desc_raw_len"] = df["description"].fillna("").astype(str).str.len().astype(np.int32)
    out["name_clean_len"] = out["name_clean"].str.len().astype(np.int32)
    out["name_clean_words"] = out["name_clean"].str.split().str.len().astype(np.int32)
    out["desc_clean_len"] = out["desc_clean"].str.len().astype(np.int32)
    out["desc_clean_words"] = out["desc_clean"].str.split().str.len().astype(np.int32)
    out["name_digit_cnt"] = out["name_clean"].str.count(r"\d").astype(np.int16)

    # 4. specs 解析与高频特征抽取
    parsed_specs = [parse_ruby_specs(v) for v in df["specs"]]
    out["specs_kv_count"] = np.array([len(d) for d in parsed_specs], dtype=np.int16)

    # 拼接 specs 文本（排除超长免责声明 _extra_note 中超过300字符的重复提示）
    spec_texts = []
    for d in parsed_specs:
        parts = []
        for k, v in d.items():
            if k == "_extra_note":
                parts.append(v[:200])
            else:
                parts.append(f"{k}: {v}")
        spec_texts.append(" | ".join(parts))
    out["specs_text"] = spec_texts

    # 5. brand 清洗并利用 specs['brand'] 补全缺失品牌
    raw_brand = df["brand"].fillna("").astype(str).str.strip()
    raw_brand = raw_brand.where(raw_brand.str.lower() != "nan", "")
    spec_brand = pd.Series([d.get("brand", "").strip() for d in parsed_specs])

    missing_before = (raw_brand == "").sum()
    filled_brand = raw_brand.where(raw_brand != "", spec_brand)
    missing_after = (filled_brand == "").sum()
    logger.info(f"品牌缺失补全: 原缺失 {missing_before} 条 -> 利用 specs['brand'] 后剩余缺失 {missing_after} 条 (成功挽回 {missing_before - missing_after} 条)")

    out["brand_clean"] = filled_brand.str.lower().replace("", "__missing__")
    out["has_brand"] = (out["brand_clean"] != "__missing__").astype(np.int8)

    # 6. 提取数值型与二值型重要规格特征（统一用 num_ 前缀，避免与 Top-25 字符串列 spec_* 冲突）
    out["num_pack_of"] = np.array(
        [extract_pack_of(d, n) for d, n in zip(parsed_specs, out["name_clean"])],
        dtype=np.float32,
    )
    out["num_weight_g"] = np.array(
        [extract_weight_grams(d) for d in parsed_specs],
        dtype=np.float32,
    )
    out["num_has_warranty"] = np.array(
        [1 if ("warranty summary" in d or "covered in warranty" in d) else 0 for d in parsed_specs],
        dtype=np.int8,
    )
    out["num_has_certification"] = np.array(
        [1 if "certification" in d else 0 for d in parsed_specs],
        dtype=np.int8,
    )

    # 7. 提取 Top-K 高频 specs 属性列（供树模型与 CatBoost 直接使用）
    for k in top_spec_keys:
        col_name = "spec_" + re.sub(r"[^a-z0-9]+", "_", k).strip("_")
        out[col_name] = [d.get(k, "__missing__").lower()[:80] for d in parsed_specs]

    # 8. 组合全文本字段（供 TF-IDF / 文本模型使用）
    out["all_text"] = (
        out["name_clean"] + " | "
        + out["category_clean"] + " | "
        + out["brand_clean"].replace("__missing__", "") + " | "
        + out["specs_text"] + " | "
        + out["desc_clean"]
    )
    return out


def main():
    logger = get_logger("preprocess", log_dir=LOGS_DIR, log_filename="03_preprocess.log")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("========== 开始加载原始数据 ==========")
    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    test_raw = pd.read_csv(DATA_DIR / "test.csv")
    logger.info(f"加载完成 -> Train: {train_raw.shape}, Test: {test_raw.shape}")

    # 仅在训练集上统计 Top 25 高频 specs Key（防止任何测试集词表信息泄露）
    key_counter = Counter()
    for v in train_raw["specs"]:
        d = parse_ruby_specs(v)
        for k in d.keys():
            if k not in ("_extra_note", "brand"):
                key_counter[k] += 1
    top_spec_keys = [k for k, _ in key_counter.most_common(25)]
    logger.info(f"选定 Top 25 高频规格键: {top_spec_keys}")

    logger.info("---------- 处理训练集 ----------")
    train_clean = process_dataframe(train_raw, top_spec_keys, logger)
    logger.info("---------- 处理测试集 ----------")
    test_clean = process_dataframe(test_raw, top_spec_keys, logger)

    # 打印前 5 条解密前后对比，供人工与报告核验
    logger.info("========== 文本解密清洗效果核验（前5条 + 高价样例） ==========")
    sample_indices = [0, 1, 2, 3, 4] + train_raw.sort_values("price", ascending=False).index[:2].tolist()
    for idx in sample_indices:
        logger.info(f"[样本 id={train_clean.loc[idx, 'id']} | price={train_clean.loc[idx, 'price']}]")
        logger.info(f"  brand_clean : {train_clean.loc[idx, 'brand_clean']}")
        logger.info(f"  cat_1..leaf : {train_clean.loc[idx, 'cat_1']} -> ... -> {train_clean.loc[idx, 'cat_leaf']}")
        logger.info(f"  name_raw    : {str(train_raw.loc[idx, 'name'])[:110]}")
        logger.info(f"  name_clean  : {train_clean.loc[idx, 'name_clean'][:150]}")
        logger.info(f"  desc_clean  : {train_clean.loc[idx, 'desc_clean'][:180]}")

    train_out = OUTPUTS_DIR / "train_clean.pkl"
    test_out = OUTPUTS_DIR / "test_clean.pkl"
    train_clean.to_pickle(train_out)
    test_clean.to_pickle(test_out)

    logger.info(f"清洗后数据维度 -> Train: {train_clean.shape}, Test: {test_clean.shape}")
    logger.info(f"已保存清洗数据: {train_out} 与 {test_out}")
    logger.info("========== 数据清洗与基础特征工程完成 ==========")


if __name__ == "__main__":
    main()