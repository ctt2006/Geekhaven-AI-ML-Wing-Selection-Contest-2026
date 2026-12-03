import argparse
import os
import random
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils_log import get_logger

LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"
SUB_DIR = BASE_DIR / "submissions"

MODEL_ID = "answerdotai/ModernBERT-base"
MAX_LEN = 320
BATCH_SIZE = 12
GRAD_ACCUM = 2  # 等效 batch_size = 24，兼顾显存安全(<4GB)与收敛稳定性


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s" if m > 0 else f"{s}s"


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_prompt_texts(df: pd.DataFrame) -> list[str]:
    """将结构化字段置前、长描述置后，保证截断时绝不丢失关键定价信息"""
    texts = []
    for _, r in df.iterrows():
        rating_str = f"{r['rating_num']:.1f}" if pd.notna(r["rating_num"]) else "none"
        brand_str = "unknown" if r["brand_clean"] == "__missing__" else str(r["brand_clean"])
        txt = (
            f"Product: {r['name_clean']} | "
            f"Brand: {brand_str} | "
            f"Category: {r['category_clean']} | "
            f"Rating: {rating_str} | "
            f"Pack: {int(r['num_pack_of'])} | "
            f"Specs: {str(r['specs_text'])[:450]} | "
            f"Description: {str(r['desc_clean'])[:900]}"
        )
        texts.append(txt)
    return texts


def extract_numeric_matrix(df: pd.DataFrame) -> np.ndarray:
    num_df = pd.DataFrame({
        "rating_num": df["rating_num"].astype(np.float32),
        "has_rating": df["has_rating"].astype(np.float32),
        "cat_depth": df["cat_depth"].astype(np.float32),
        "name_clean_len": df["name_clean_len"].astype(np.float32),
        "name_clean_words": df["name_clean_words"].astype(np.float32),
        "desc_clean_len": df["desc_clean_len"].astype(np.float32),
        "log_desc_len": np.log1p(df["desc_clean_len"].clip(lower=0)).astype(np.float32),
        "specs_kv_count": df["specs_kv_count"].astype(np.float32),
        "has_brand": df["has_brand"].astype(np.float32),
        "num_pack_of": df["num_pack_of"].astype(np.float32),
        "log_pack_of": np.log1p(df["num_pack_of"].clip(lower=0)).astype(np.float32),
        "num_weight_g": df["num_weight_g"].astype(np.float32),
        "log_weight_g": np.log1p(df["num_weight_g"].clip(lower=0)).astype(np.float32),
        "num_has_warranty": df["num_has_warranty"].astype(np.float32),
        "num_has_certification": df["num_has_certification"].astype(np.float32),
    })
    return num_df.values


class PriceTextDataset(Dataset):
    def __init__(self, input_ids_list, num_arr, y_arr=None):
        self.input_ids_list = input_ids_list
        self.num_arr = num_arr
        self.y_arr = y_arr

    def __len__(self):
        return len(self.input_ids_list)

    def __getitem__(self, idx):
        item = {"input_ids": self.input_ids_list[idx], "num": self.num_arr[idx]}
        if self.y_arr is not None:
            item["y"] = self.y_arr[idx]
        return item


def make_collate_fn(pad_id: int):
    def collate_fn(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_l), dtype=torch.long)
        nums = torch.from_numpy(np.stack([x["num"] for x in batch])).float()
        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            input_ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = 1
        if "y" in batch[0]:
            ys = torch.tensor([x["y"] for x in batch], dtype=torch.float32)
            return input_ids, attention_mask, nums, ys
        return input_ids, attention_mask, nums

    return collate_fn


class ModernBERTPriceNet(nn.Module):
    def __init__(self, model_id: str, num_cont: int, init_bias: float):
        super().__init__()
        try:
            self.backbone = AutoModel.from_pretrained(model_id, attn_implementation="sdpa")
        except Exception:
            self.backbone = AutoModel.from_pretrained(model_id)

        hidden_sz = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_sz + num_cont),
            nn.Dropout(0.20),
            nn.Linear(hidden_sz + num_cont, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )
        nn.init.constant_(self.head[-1].bias, init_bias)

    def forward(self, input_ids, attention_mask, num_feats):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state
        mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        pooled = (last_hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)
        combined = torch.cat([pooled, num_feats], dim=1)
        return self.head(combined).squeeze(-1)


@torch.no_grad()
def predict_loader(model, loader, device, amp_dtype):
    model.eval()
    preds = []
    use_amp = device.type == "cuda"
    for input_ids, attention_mask, nums in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        nums = nums.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids, attention_mask, nums)
        preds.append(out.float().cpu().numpy())
    return np.clip(np.concatenate(preds, axis=0), 0.0, 14.0)


def train_fold(fold, tr_ids, va_ids, te_ids, tr_num, va_num, te_num, y_tr_log, y_va_log, y_va_raw, pad_id, device, logger):
    seed_everything(42 + fold)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    collate_fn = make_collate_fn(pad_id)
    tr_loader = DataLoader(
        PriceTextDataset(tr_ids, tr_num, y_tr_log.astype(np.float32)),
        batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=use_amp,
    )
    va_loader = DataLoader(
        PriceTextDataset(va_ids, va_num),
        batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=use_amp,
    )
    te_loader = DataLoader(
        PriceTextDataset(te_ids, te_num),
        batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=use_amp,
    )

    model = ModernBERTPriceNet(MODEL_ID, num_cont=tr_num.shape[1], init_bias=float(np.mean(y_tr_log))).to(device)

    epochs = 4
    total_opt_steps = (len(tr_loader) // GRAD_ACCUM + 1) * epochs
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 4e-5, "weight_decay": 0.01},
            {"params": model.head.parameters(), "lr": 3e-4, "weight_decay": 0.01},
        ]
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_opt_steps), num_training_steps=total_opt_steps
    )
    criterion = nn.MSELoss()

    best_va_log_rmse = 1e18
    best_va_pred_log = None
    best_te_pred_log = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        running_n = 0
        optimizer.zero_grad()

        total_batches = len(tr_loader)
        for step, (input_ids, attention_mask, nums, ys) in enumerate(tr_loader, 1):
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            nums = nums.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred = model(input_ids, attention_mask, nums)
                loss = criterion(pred, ys) / GRAD_ACCUM

            scaler.scale(loss).backward()
            running_loss += (loss.item() * GRAD_ACCUM) * len(ys)
            running_n += len(ys)

            if step % GRAD_ACCUM == 0 or step == total_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % 200 == 0 or step == total_batches:
                elapsed = time.time() - ep_t0
                eta = elapsed / step * (total_batches - step)
                logger.info(
                    f"  [ModernBERT Fold {fold} | Ep {epoch}/{epochs}] Step {step:4d}/{total_batches} "
                    f"({step/total_batches*100:5.1f}%) | Train MSE(log): {running_loss/running_n:.5f} | "
                    f"本Epoch已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}"
                )

        va_pred_log = predict_loader(model, va_loader, device, amp_dtype)
        va_log_rmse = rmse(y_va_log, va_pred_log)
        va_raw_rmse = rmse(y_va_raw, np.expm1(va_pred_log))
        logger.info(
            f"  --> [Fold {fold} Epoch {epoch}/{epochs} 验证] Val Log-RMSE={va_log_rmse:.5f} | Val Raw-RMSE={va_raw_rmse:.2f}"
        )

        if va_log_rmse < best_va_log_rmse:
            best_va_log_rmse = va_log_rmse
            best_va_pred_log = va_pred_log.copy()
            best_te_pred_log = predict_loader(model, te_loader, device, amp_dtype)
            best_epoch = epoch

    # 释放显存
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_va_log_rmse, best_va_pred_log, best_te_pred_log, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="指定要运行的折，例如 --folds 0")
    args = parser.parse_args()

    logger = get_logger("modernbert", log_dir=LOGS_DIR, log_filename="10_modernbert.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"运行设备: {device} | 模型: {MODEL_ID} | max_len={MAX_LEN}")
    if device.type == "cuda":
        logger.info(f"显卡: {torch.cuda.get_device_name(0)} | 原生bf16支持: {torch.cuda.is_bf16_supported()}")

    logger.info("========== 1. 加载数据并构建序列化文本与数值输入 ==========")
    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    tr_texts = build_prompt_texts(train_clean)
    te_texts = build_prompt_texts(test_clean)
    tr_num_all = extract_numeric_matrix(train_clean)
    te_num_all = extract_numeric_matrix(test_clean)

    logger.info(f"正在加载分词器并一次性预分词 ({MODEL_ID}) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    t_tok = time.time()
    tr_enc = tokenizer(tr_texts, truncation=True, max_length=MAX_LEN, padding=False)["input_ids"]
    te_enc = tokenizer(te_texts, truncation=True, max_length=MAX_LEN, padding=False)["input_ids"]
    logger.info(f"预分词完成，耗时 {fmt_time(time.time() - t_tok)} (样本数 Train={len(tr_enc)}, Test={len(te_enc)})")

    logger.info(f"========== 2. 开始微调 ModernBERT (目标折: {args.folds}) ==========")
    t_all = time.time()
    for done_idx, fold in enumerate(args.folds, 1):
        fold_cache = OUTPUTS_DIR / f"modernbert_fold_{fold}.npz"
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        if fold_cache.exists():
            logger.info(f"Fold {fold} 缓存已存在 ({fold_cache})，直接跳过。")
            continue

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        tr_num = np.clip(np.nan_to_num(scaler.fit_transform(imputer.fit_transform(tr_num_all[tr_idx]))), -10.0, 10.0).astype(np.float32)
        va_num = np.clip(np.nan_to_num(scaler.transform(imputer.transform(tr_num_all[va_idx]))), -10.0, 10.0).astype(np.float32)
        te_num = np.clip(np.nan_to_num(scaler.transform(imputer.transform(te_num_all))), -10.0, 10.0).astype(np.float32)

        tr_ids = [tr_enc[i] for i in tr_idx]
        va_ids = [tr_enc[i] for i in va_idx]

        va_log_rmse, va_pred_log, te_pred_log, best_ep = train_fold(
            fold, tr_ids, va_ids, te_enc, tr_num, va_num, te_num,
            y_log[tr_idx], y_log[va_idx], y_raw[va_idx], pad_id, device, logger
        )

        np.savez(fold_cache, va_idx=va_idx, va_pred_log=va_pred_log, te_pred_log=te_pred_log)
        elapsed = time.time() - t_all
        eta = elapsed / done_idx * (len(args.folds) - done_idx)
        logger.info(
            f"==> [Fold {fold} 完成 ({done_idx}/{len(args.folds)}) | BestEpoch={best_ep}] "
            f"Val Log-RMSE={va_log_rmse:.5f} | Val Raw-RMSE={rmse(y_raw[va_idx], np.expm1(va_pred_log)):.2f} | "
            f"总已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}"
        )

    # 检查是否已集齐全部 5 折，若齐则汇总生成提交文件
    all_exist = all((OUTPUTS_DIR / f"modernbert_fold_{f}.npz").exists() for f in range(5))
    if all_exist:
        logger.info("========== 3. 集齐全部 5 折，汇总生成 ModernBERT 提交文件 ==========")
        oof_mb = np.zeros(len(train_clean), dtype=np.float64)
        test_mb = np.zeros(len(test_clean), dtype=np.float64)
        for f in range(5):
            data = np.load(OUTPUTS_DIR / f"modernbert_fold_{f}.npz")
            oof_mb[data["va_idx"]] = np.expm1(data["va_pred_log"])
            test_mb += np.expm1(data["te_pred_log"]) / 5.0

        mask_no_f0 = folds != 0
        logger.info(
            f"[ModernBERT-base 5-Fold 汇总] Log-RMSE={rmse(y_log, np.log1p(oof_mb)):.5f} | "
            f"Raw-RMSE(全5折)={rmse(y_raw, oof_mb):.2f} | Raw-RMSE(Fold1~4)={rmse(y_raw[mask_no_f0], oof_mb[mask_no_f0]):.2f}"
        )
        np.save(OUTPUTS_DIR / "oof_modernbert.npy", oof_mb)
        np.save(OUTPUTS_DIR / "test_modernbert.npy", test_mb)

        sub = pd.DataFrame({"id": test_clean["id"].values, "price": test_mb})
        sub_path = SUB_DIR / "sub_09_modernbert.csv"
        sub.to_csv(sub_path, index=False)
        logger.info(f"已保存 ModernBERT 提交文件: {sub_path} | 预测范围: {sub['price'].min():.2f} ~ {sub['price'].max():.2f}")
    else:
        done_list = [f for f in range(5) if (OUTPUTS_DIR / f"modernbert_fold_{f}.npz").exists()]
        logger.info(f"当前已缓存折: {done_list}。跑完剩余折后将自动生成完整 5 折提交文件。")

    logger.info("========== ModernBERT 流程结束 ==========")


if __name__ == "__main__":
    main()