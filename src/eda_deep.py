import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils_log import get_logger

DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"


def parse_ruby_specs(val):
    """解析 Ruby 风格哈希字符串: {"product_specification"=>[{"key"=>..., "value"=>...}]}"""
    if pd.isna(val) or str(val).strip() == "":
        return "empty", []
    s = str(val).strip()
    s_json = re.sub(r'"\s*=>\s*', '": ', s)
    s_json = re.sub(r":\s*nil\b", ": null", s_json)
    try:
        obj = json.loads(s_json)
        if isinstance(obj, dict) and "product_specification" in obj:
            items = obj["product_specification"]
            if isinstance(items, list):
                return "json_ok", items
            elif isinstance(items, dict):
                return "json_ok_dict", [items]
            elif items is None:
                return "json_empty_spec", []
        return "json_other", []
    except Exception:
        pairs = re.findall(
            r'"key"\s*=>\s*"((?:[^"\\]|\\.)*)"\s*,\s*"value"\s*=>\s*"((?:[^"\\]|\\.)*)"',
            s,
        )
        if pairs:
            return "regex_ok", [{"key": k, "value": v} for k, v in pairs]
        return "fail", []


def caesar_shift(text: str, shift: int) -> str:
    """对英文字母做凯撒移位（例如 shift=-3 表示往前推3位解密）"""
    res = []
    for ch in str(text):
        if "a" <= ch <= "z":
            res.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
        elif "A" <= ch <= "Z":
            res.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
        else:
            res.append(ch)
    return "".join(res)


def main():
    logger = get_logger("eda_deep", log_dir=LOGS_DIR, log_filename="02_eda_deep.log")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    # 1. 测试 Ruby specs 解析效果
    logger.info("========== 1. specs 新解析器测试 ==========")
    tr_status, te_status = Counter(), Counter()
    key_counter = Counter()
    failed_samples = []

    for v in train["specs"]:
        st, items = parse_ruby_specs(v)
        tr_status[st] += 1
        if st == "fail" and len(failed_samples) < 3:
            failed_samples.append(str(v)[:200])
        for it in items:
            if isinstance(it, dict) and "key" in it:
                key_counter[str(it["key"]).strip().lower()] += 1

    for v in test["specs"]:
        st, _ = parse_ruby_specs(v)
        te_status[st] += 1

    logger.info(f"Train specs 解析统计: {dict(tr_status)}")
    logger.info(f"Test  specs 解析统计: {dict(te_status)}")
    if failed_samples:
        logger.info(f"解析失败样例: {failed_samples}")
    logger.info(f"specs 高频 Key Top 35: {key_counter.most_common(35)}")

    # 2. 检查 category >> 拆分后的真实层级
    logger.info("========== 2. category (按 >> 拆分) 统计 ==========")
    tr_depths = train["category"].astype(str).apply(lambda x: len([p for p in x.split(">>") if p.strip()]))
    logger.info(f"真实层级深度分布: {tr_depths.value_counts().sort_index().to_dict()}")
    l1_top = train["category"].astype(str).apply(lambda x: x.split(">>")[0].strip()).value_counts().head(15)
    logger.info(f"一级大类 Top 15: {l1_top.to_dict()}")

    # 3. 探索 name 与 description 凯撒解密规律
    logger.info("========== 3. 文本解密规律探查 (前5条样本) ==========")
    for idx in range(5):
        row = train.iloc[idx]
        name_raw = str(row["name"])
        desc_raw = str(row["description"])
        logger.info(f"--- 样本 {idx} | price={row['price']} | brand={row['brand']} | cat={str(row['category'])[:60]} ---")
        logger.info(f"  [name 原文前180]: {name_raw[:180]}")
        logger.info(f"  [name shift-3]:  {caesar_shift(name_raw[:180], -3)}")
        logger.info(f"  [name shift-4]:  {caesar_shift(name_raw[:180], -4)}")
        logger.info(f"  [desc 原文前200]: {desc_raw[:200]}")
        logger.info(f"  [desc shift-3]:  {caesar_shift(desc_raw[:200], -3)}")

    # 4. 查看最贵 Top 10 高价商品
    logger.info("========== 4. 价格最高 Top 10 商品 ==========")
    top10 = train.sort_values("price", ascending=False).head(10)
    for _, r in top10.iterrows():
        _, items = parse_ruby_specs(r["specs"])
        spec_preview = {it.get("key"): it.get("value") for it in items[:5] if isinstance(it, dict)}
        logger.info(
            f"  price={r['price']:,.1f} | brand={r['brand']} | "
            f"cat={str(r['category'])[:70]} | specs前5={spec_preview}"
        )

    logger.info("========== 定向深挖完成 ==========")


if __name__ == "__main__":
    main()