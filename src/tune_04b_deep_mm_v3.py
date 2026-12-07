import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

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


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GatedResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, dim * 2)
        self.w_out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.w_gate(h).chunk(2, dim=-1)
        h = self.drop(F.silu(u) * v)
        return x + self.drop(self.w_out(h))


class WideAndDeepMultimodalNet(nn.Module):
    """Wide & Deep v3：保留线性稀疏直连(类似Ridge) + 窄瓶颈文本投影 + Depth 1~2 浅层 SwiGLU"""
    def __init__(self, tfidf_dim, cat_dims, num_cont, hidden_dim, depth, dropout, text_dropout, init_bias):
        super().__init__()
        self.wide_text = nn.Linear(tfidf_dim, 1, bias=False)

        self.text_branch = nn.Sequential(
            nn.Dropout(text_dropout),
            nn.Linear(tfidf_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.embeddings = nn.ModuleList([nn.Embedding(v, d) for v, d in cat_dims])
        self.cat_branch = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(sum(d for _, d in cat_dims), 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.cont_branch = nn.Sequential(
            nn.Linear(num_cont, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.fusion_in = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([GatedResBlock(hidden_dim, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        nn.init.constant_(self.head[-1].bias, init_bias)

    def forward(self, x_txt, x_cat, x_cont):
        wide_out = self.wide_text(x_txt).squeeze(-1)
        f_txt = self.text_branch(x_txt)
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        f_cat = self.cat_branch(torch.cat(embs, dim=1))
        f_cont = self.cont_branch(x_cont)
        h = self.fusion_in(torch.cat([f_txt, f_cat, f_cont], dim=1))
        for blk in self.blocks:
            h = blk(h)
        deep_out = self.head(h).squeeze(-1)
        return wide_out + deep_out


def prepare_fold_inputs(tr_idx, va_idx, X_tr_df, X_va_df, X_te_df, tr_text, te_text):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, min_df=2, sublinear_tf=True, dtype=np.float32)
    X_tr_txt = vec.fit_transform(tr_text.iloc[tr_idx])
    X_va_txt = vec.transform(tr_text.iloc[va_idx])
    X_te_txt = vec.transform(te_text)

    cat_cols = [c for c in X_tr_df.columns if c.startswith("cat_id_")]
    cont_cols = [c for c in X_tr_df.columns if not c.startswith("cat_id_")]

    cat_dims, tr_cats, va_cats, te_cats = [], [], [], []
    for c in cat_cols:
        vocab_size = max(max(int(X_tr_df[c].max()), 0) + 1, 2)
        emb_dim = min(24, max(4, int(round(vocab_size ** 0.4))))
        cat_dims.append((vocab_size, emb_dim))
        tr_cats.append(np.clip(X_tr_df[c].values, 0, vocab_size - 1))
        va_cats.append(np.clip(X_va_df[c].values, 0, vocab_size - 1))
        te_cats.append(np.clip(X_te_df[c].values, 0, vocab_size - 1))

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    tr_c = scaler.fit_transform(imputer.fit_transform(X_tr_df[cont_cols].values))
    va_c = scaler.transform(imputer.transform(X_va_df[cont_cols].values))
    te_c = scaler.transform(imputer.transform(X_te_df[cont_cols].values))

    return (
        cat_dims,
        X_tr_txt, np.stack(tr_cats, axis=1).astype(np.int64), np.clip(np.nan_to_num(tr_c), -10.0, 10.0).astype(np.float32),
        X_va_txt, np.stack(va_cats, axis=1).astype(np.int64), np.clip(np.nan_to_num(va_c), -10.0, 10.0).astype(np.float32),
        X_te_txt, np.stack(te_cats, axis=1).astype(np.int64), np.clip(np.nan_to_num(te_c), -10.0, 10.0).astype(np.float32),
    )


@torch.no_grad()
def predict_in_chunks(model, X_txt_csr, cat_t, cont_t, device, chunk_size=512):
    model.eval()
    preds = []
    for s in range(0, X_txt_csr.shape[0], chunk_size):
        e = min(s + chunk_size, X_txt_csr.shape[0])
        b_txt = torch.from_numpy(X_txt_csr[s:e].toarray()).to(device)
        preds.append(model(b_txt, cat_t[s:e], cont_t[s:e]).cpu().numpy())
    return np.clip(np.concatenate(preds, axis=0), 0.0, 14.0)


def train_one_fold(fold, prep, y_tr_log, y_va_log, y_va_raw, cfg, device, logger=None, log_epochs=False):
    seed_everything(42 + fold)
    cat_dims, X_tr_txt, X_tr_cat, X_tr_cont, X_va_txt, X_va_cat, X_va_cont, X_te_txt, X_te_cat, X_te_cont = prep

    tr_cat_t = torch.from_numpy(X_tr_cat).to(device)
    tr_cont_t = torch.from_numpy(X_tr_cont).to(device)
    tr_y_t = torch.from_numpy(y_tr_log.astype(np.float32)).to(device)
    va_cat_t, va_cont_t = torch.from_numpy(X_va_cat).to(device), torch.from_numpy(X_va_cont).to(device)
    te_cat_t, te_cont_t = torch.from_numpy(X_te_cat).to(device), torch.from_numpy(X_te_cont).to(device)

    model = WideAndDeepMultimodalNet(
        X_tr_txt.shape[1], cat_dims, X_tr_cont.shape[1],
        cfg["hidden_dim"], cfg["depth"], cfg["dropout"], cfg["text_dropout"], float(np.mean(y_tr_log)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.wide_text.parameters(), "weight_decay": cfg["wide_wd"]},
            {"params": model.text_branch.parameters(), "weight_decay": cfg["text_wd"]},
            {"params": model.embeddings.parameters(), "weight_decay": 1e-4},
            {"params": model.cat_branch.parameters(), "weight_decay": 1e-4},
            {"params": model.cont_branch.parameters(), "weight_decay": 1e-4},
            {"params": model.fusion_in.parameters(), "weight_decay": 1e-4},
            {"params": model.blocks.parameters(), "weight_decay": 1e-4},
            {"params": model.head.parameters(), "weight_decay": 1e-4},
        ],
        lr=cfg["lr"],
    )
    epochs = cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    n_train, batch_size = X_tr_txt.shape[0], 128
    best_va_log_rmse, best_va_pred_log, best_state, best_epoch, patience_cnt = 1e18, None, None, 0, 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        total_loss = 0.0
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size].numpy()
            b_txt = torch.from_numpy(X_tr_txt[idx].toarray()).to(device)
            optimizer.zero_grad()
            pred = model(b_txt, tr_cat_t[idx], tr_cont_t[idx])
            loss = criterion(pred, tr_y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item() * len(idx)
        scheduler.step()

        va_pred_log = predict_in_chunks(model, X_va_txt, va_cat_t, va_cont_t, device)
        va_log_rmse = rmse(y_va_log, va_pred_log)
        if va_log_rmse < best_va_log_rmse:
            best_va_log_rmse, best_va_pred_log, best_epoch, patience_cnt = va_log_rmse, va_pred_log.copy(), epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_cnt += 1

        if log_epochs and logger and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            elapsed = time.time() - t0
            eta = elapsed / epoch * (epochs - epoch)
            logger.info(
                f"  [04b-v3 Fold {fold}] Epoch {epoch:2d}/{epochs} | Train MSE: {total_loss/n_train:.5f} | "
                f"Val Log-RMSE: {va_log_rmse:.5f} | Val Raw-RMSE: {rmse(y_va_raw, np.expm1(va_pred_log)):.2f} | "
                f"本折已用 {fmt_time(elapsed)} | 本折剩余 {fmt_time(eta)}"
            )
        if patience_cnt >= cfg["patience"]:
            if log_epochs and logger:
                logger.info(f"  [04b-v3 Fold {fold}] 触发 EarlyStopping (Epoch {epoch}, BestEpoch={best_epoch})")
            break

    model.load_state_dict(best_state)
    te_pred_log = predict_in_chunks(model, X_te_txt, te_cat_t, te_cont_t, device)
    return best_va_log_rmse, best_va_pred_log, te_pred_log, best_epoch


def main():
    logger = get_logger("tune_04b_deep_mm_v3", log_dir=LOGS_DIR, log_filename="17_tune_04b_deep_mm_v3.log")
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"运行设备: {device}")

    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    folds = np.load(OUTPUTS_DIR / "folds.npy")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    mask_no_f0 = folds != 0

    tr_text = (
        train_clean["name_clean"].fillna("") + " | " + train_clean["category_clean"].fillna("") + " | "
        + train_clean["specs_text"].fillna("") + " | " + train_clean["desc_clean"].fillna("").str[:600]
    )
    te_text = (
        test_clean["name_clean"].fillna("") + " | " + test_clean["category_clean"].fillna("") + " | "
        + test_clean["specs_text"].fillna("") + " | " + test_clean["desc_clean"].fillna("").str[:600]
    )

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        fold_data = pickle.load(f)["fold_data"]

    prepared_folds = []
    for tr_idx, va_idx, X_tr_df, X_va_df, X_te_df in fold_data:
        prepared_folds.append((tr_idx, va_idx, prepare_fold_inputs(tr_idx, va_idx, X_tr_df, X_va_df, X_te_df, tr_text, te_text)))

    logger.info("========== 1. 04b-v3 Wide&Deep 浅层甜蜜点调参对比 (3组 x 2 Folds = 6步) ==========")
    configs = [
        {"name": "D2-W256-WD-Light", "depth": 2, "hidden_dim": 256, "dropout": 0.25, "text_dropout": 0.30, "text_wd": 3e-3, "wide_wd": 5e-3, "lr": 8e-4, "epochs": 35, "patience": 8},
        {"name": "D2-W256-WD-Mid",   "depth": 2, "hidden_dim": 256, "dropout": 0.25, "text_dropout": 0.35, "text_wd": 6e-3, "wide_wd": 1e-2, "lr": 6e-4, "epochs": 35, "patience": 8},
        {"name": "D1-W256-WD-Mid",   "depth": 1, "hidden_dim": 256, "dropout": 0.20, "text_dropout": 0.35, "text_wd": 5e-3, "wide_wd": 8e-3, "lr": 8e-4, "epochs": 35, "patience": 8},
    ]

    best_cfg, best_s = configs[0], 1e18
    step, total_steps, t0 = 0, len(configs) * 2, time.time()
    for cfg in configs:
        sc_list = []
        for f_idx in [0, 1]:
            tr_idx, va_idx, prep = prepared_folds[f_idx]
            s_val, _, _, ep = train_one_fold(f_idx, prep, y_log[tr_idx], y_log[va_idx], y_raw[va_idx], cfg, device)
            sc_list.append(s_val)
            step += 1
            elapsed = time.time() - t0
            logger.info(
                f"  [调参 {step}/{total_steps} ({step/total_steps*100:5.1f}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(elapsed/step*(total_steps-step))}] "
                f"{cfg['name']} Fold {f_idx} -> BestEpoch={ep:2d}, Log-RMSE={s_val:.5f}"
            )
        mean_s = float(np.mean(sc_list))
        logger.info(f"  --> [{cfg['name']}] 2折平均 Log-RMSE={mean_s:.5f}")
        if mean_s < best_s:
            best_s, best_cfg = mean_s, cfg

    logger.info(f"========== 2. 使用最优 Wide&Deep 配置重训 5-Fold: {best_cfg['name']} ==========")
    oof_v3 = np.zeros(len(train_clean), dtype=np.float64)
    test_v3 = np.zeros(len(test_clean), dtype=np.float64)
    t_f = time.time()
    for fold in range(5):
        tr_idx, va_idx, prep = prepared_folds[fold]
        va_s, va_p_log, te_p_log, ep = train_one_fold(
            fold, prep, y_log[tr_idx], y_log[va_idx], y_raw[va_idx], best_cfg, device, logger=logger, log_epochs=True
        )
        oof_v3[va_idx] = np.expm1(va_p_log)
        test_v3 += np.expm1(te_p_log) / 5.0
        elapsed = time.time() - t_f
        logger.info(
            f"  --> [Fold {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(elapsed/(fold+1)*(4-fold))}] "
            f"BestEpoch={ep:2d} | Val Log-RMSE={va_s:.5f}"
        )

    logger.info(
        f"========== 04b-v3 汇总 (原版09 Log-RMSE=0.44942): "
        f"Log-RMSE={rmse(y_log, np.log1p(oof_v3)):.5f} | Raw-All={rmse(y_raw, oof_v3):.2f} | "
        f"Raw-Fold1~4={rmse(y_raw[mask_no_f0], oof_v3[mask_no_f0]):.2f} | MaxPred={test_v3.max():.1f} =========="
    )
    np.save(OUTPUTS_DIR / "oof_04b_deep_mm_v3.npy", oof_v3)
    np.save(OUTPUTS_DIR / "test_04b_deep_mm_v3.npy", test_v3)
    sub_path = SUB_DIR / "sub_18_04b_deep_mm_v3.csv"
    pd.DataFrame({"id": test_clean["id"].values, "price": test_v3}).to_csv(sub_path, index=False)
    logger.info(f"已保存提交文件: {sub_path}")


if __name__ == "__main__":
    main()