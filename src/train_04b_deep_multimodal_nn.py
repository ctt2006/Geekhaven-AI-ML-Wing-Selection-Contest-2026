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
    """现代表格深度学习常用 Pre-Norm + SwiGLU 门控残差块（支持更深网络稳定训练）"""
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, dim * 2)
        self.w_out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.w_gate(h).chunk(2, dim=-1)
        h = F.silu(u) * v
        h = self.drop(h)
        h = self.w_out(h)
        return x + self.drop(h)


class DeepMultimodalPriceNet(nn.Module):
    """三分支融合深层网络：端到端稀疏 TF-IDF 投影 + 实体嵌入 + 连续特征 -> 深层 SwiGLU 残差主干"""
    def __init__(
        self,
        tfidf_dim: int,
        cat_dims: list[tuple[int, int]],
        num_cont: int,
        hidden_dim: int,
        depth: int,
        dropout: float,
        text_dropout: float,
        init_bias: float,
    ):
        super().__init__()
        # 分支 1：高维 TF-IDF 文本投影分支（高正则+词Dropout防记忆过拟合）
        self.text_branch = nn.Sequential(
            nn.Dropout(text_dropout),
            nn.Linear(tfidf_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        # 分支 2：离散类别实体嵌入分支
        self.embeddings = nn.ModuleList([nn.Embedding(v, d) for v, d in cat_dims])
        total_emb_dim = sum(d for _, d in cat_dims)
        self.cat_branch = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(total_emb_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        # 分支 3：连续与表格统计特征分支
        self.cont_branch = nn.Sequential(
            nn.Linear(num_cont, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        # 融合主干：384 -> hidden_dim -> depth 层 SwiGLU 残差块
        self.fusion_in = nn.Sequential(
            nn.Linear(128 * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([GatedResBlock(hidden_dim, dropout) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.head[-1].bias, init_bias)

    def forward(self, x_txt, x_cat, x_cont):
        f_txt = self.text_branch(x_txt)
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        f_cat = self.cat_branch(torch.cat(embs, dim=1))
        f_cont = self.cont_branch(x_cont)

        h = self.fusion_in(torch.cat([f_txt, f_cat, f_cont], dim=1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def build_combined_text(df: pd.DataFrame) -> pd.Series:
    return (
        df["name_clean"].fillna("") + " | "
        + df["category_clean"].fillna("") + " | "
        + df["specs_text"].fillna("") + " | "
        + df["desc_clean"].fillna("").str[:600]
    )


def prepare_fold_inputs(tr_idx, va_idx, X_tr_df, X_va_df, X_te_df, tr_text, va_text, te_text):
    # 1. 折内拟合 20,000 维 TF-IDF（保持稀疏省内存）
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True, dtype=np.float32)
    X_tr_txt = vec.fit_transform(tr_text.iloc[tr_idx])
    X_va_txt = vec.transform(va_text.iloc[va_idx])
    X_te_txt = vec.transform(te_text)

    # 2. 类别特征整数索引
    cat_cols = [c for c in X_tr_df.columns if c.startswith("cat_id_")]
    cont_cols = [c for c in X_tr_df.columns if not c.startswith("cat_id_")]

    cat_dims = []
    tr_cats, va_cats, te_cats = [], [], []
    for c in cat_cols:
        max_id = max(int(X_tr_df[c].max()), 0)
        vocab_size = max(max_id + 1, 2)
        emb_dim = min(24, max(4, int(round(vocab_size ** 0.4))))
        cat_dims.append((vocab_size, emb_dim))
        tr_cats.append(np.clip(X_tr_df[c].values, 0, vocab_size - 1))
        va_cats.append(np.clip(X_va_df[c].values, 0, vocab_size - 1))
        te_cats.append(np.clip(X_te_df[c].values, 0, vocab_size - 1))

    X_tr_cat = np.stack(tr_cats, axis=1).astype(np.int64)
    X_va_cat = np.stack(va_cats, axis=1).astype(np.int64)
    X_te_cat = np.stack(te_cats, axis=1).astype(np.int64)

    # 3. 连续特征折内标准化
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    tr_c = scaler.fit_transform(imputer.fit_transform(X_tr_df[cont_cols].values))
    va_c = scaler.transform(imputer.transform(X_va_df[cont_cols].values))
    te_c = scaler.transform(imputer.transform(X_te_df[cont_cols].values))

    X_tr_cont = np.clip(np.nan_to_num(tr_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    X_va_cont = np.clip(np.nan_to_num(va_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    X_te_cont = np.clip(np.nan_to_num(te_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)

    return cat_dims, X_tr_txt, X_tr_cat, X_tr_cont, X_va_txt, X_va_cat, X_va_cont, X_te_txt, X_te_cat, X_te_cont


@torch.no_grad()
def predict_in_chunks(model, X_txt_csr, cat_t, cont_t, device, chunk_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    n = X_txt_csr.shape[0]
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        b_txt = torch.from_numpy(X_txt_csr[s:e].toarray()).to(device)
        out = model(b_txt, cat_t[s:e], cont_t[s:e])
        preds.append(out.cpu().numpy())
    return np.clip(np.concatenate(preds, axis=0), 0.0, 14.0)


def train_one_fold(fold, prep, y_tr_log, y_va_log, y_va_raw, cfg, device, logger=None, log_epochs=False):
    seed_everything(42 + fold)
    cat_dims, X_tr_txt, X_tr_cat, X_tr_cont, X_va_txt, X_va_cat, X_va_cont, X_te_txt, X_te_cat, X_te_cont = prep

    tr_cat_t = torch.from_numpy(X_tr_cat).to(device)
    tr_cont_t = torch.from_numpy(X_tr_cont).to(device)
    tr_y_t = torch.from_numpy(y_tr_log.astype(np.float32)).to(device)

    va_cat_t = torch.from_numpy(X_va_cat).to(device)
    va_cont_t = torch.from_numpy(X_va_cont).to(device)
    te_cat_t = torch.from_numpy(X_te_cat).to(device)
    te_cont_t = torch.from_numpy(X_te_cont).to(device)

    model = DeepMultimodalPriceNet(
        tfidf_dim=X_tr_txt.shape[1],
        cat_dims=cat_dims,
        num_cont=X_tr_cont.shape[1],
        hidden_dim=cfg["hidden_dim"],
        depth=cfg["depth"],
        dropout=cfg["dropout"],
        text_dropout=cfg["text_dropout"],
        init_bias=float(np.mean(y_tr_log)),
    ).to(device)

    # 分组正则：对高维 TF-IDF 投影层施加类似 Ridge 的强权重衰减，其余骨干正常衰减
    optimizer = torch.optim.AdamW(
        [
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

    n_train = X_tr_txt.shape[0]
    batch_size = 128
    best_va_log_rmse = 1e18
    best_va_pred_log = None
    best_state = None
    best_epoch = 0
    patience_cnt = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        total_loss = 0.0
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size].numpy()
            b_txt = torch.from_numpy(X_tr_txt[idx].toarray()).to(device)
            b_cat = tr_cat_t[idx]
            b_cont = tr_cont_t[idx]
            b_y = tr_y_t[idx]

            optimizer.zero_grad()
            pred = model(b_txt, b_cat, b_cont)
            loss = criterion(pred, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item() * len(idx)

        scheduler.step()
        train_mse = total_loss / n_train

        va_pred_log = predict_in_chunks(model, X_va_txt, va_cat_t, va_cont_t, device)
        va_log_rmse = rmse(y_va_log, va_pred_log)
        va_raw_rmse = rmse(y_va_raw, np.expm1(va_pred_log))

        if va_log_rmse < best_va_log_rmse:
            best_va_log_rmse = va_log_rmse
            best_va_pred_log = va_pred_log.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_cnt = 0
        else:
            patience_cnt += 1

        if log_epochs and logger and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            elapsed = time.time() - t0
            eta = elapsed / epoch * (epochs - epoch)
            logger.info(
                f"  [DeepMM Fold {fold}] Epoch {epoch:2d}/{epochs} | Train MSE(log): {train_mse:.5f} | "
                f"Val Log-RMSE: {va_log_rmse:.5f} | Val Raw-RMSE: {va_raw_rmse:.2f} | "
                f"已用 {fmt_time(elapsed)} | 本折剩余 {fmt_time(eta)}"
            )

        if patience_cnt >= cfg["patience"]:
            if log_epochs and logger:
                logger.info(f"  [DeepMM Fold {fold}] 触发 EarlyStopping (Epoch {epoch}, BestEpoch={best_epoch})")
            break

    model.load_state_dict(best_state)
    te_pred_log = predict_in_chunks(model, X_te_txt, te_cat_t, te_cont_t, device)
    return best_va_log_rmse, best_va_pred_log, te_pred_log, best_epoch


def main():
    logger = get_logger("deep_multimodal_nn", log_dir=LOGS_DIR, log_filename="09_deep_multimodal_nn.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"PyTorch 版本: {torch.__version__} | 运行设备: {device}")
    if device.type == "cuda":
        logger.info(f"显卡型号: {torch.cuda.get_device_name(0)}")

    logger.info("========== 1. 准备 5-Fold 稀疏 TF-IDF + 表格多模态输入 ==========")
    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    tr_text_all = build_combined_text(train_clean)
    te_text_all = build_combined_text(test_clean)

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    fold_data = cache["fold_data"]

    prepared_folds = []
    for fold, (tr_idx, va_idx, X_tr_df, X_va_df, X_te_df) in enumerate(fold_data):
        prep = prepare_fold_inputs(tr_idx, va_idx, X_tr_df, X_va_df, X_te_df, tr_text_all, tr_text_all, te_text_all)
        prepared_folds.append((tr_idx, va_idx, prep))
        logger.info(f"  Fold {fold} 多模态特征就绪: TF-IDF={prep[1].shape[1]}维, 嵌入={len(prep[0])}列, 连续={prep[3].shape[1]}维")

    # 2. 深度与超参数对照实验（Depth = 2 vs 4 vs 6）
    logger.info("========== 2. 网络深度与超参数对比实验 (4组配置 x 2 Folds = 8步) ==========")
    configs = [
        {"name": "Depth2-W256", "depth": 2, "hidden_dim": 256, "dropout": 0.25, "text_dropout": 0.35, "text_wd": 5e-3, "lr": 1e-3, "epochs": 35, "patience": 8},
        {"name": "Depth4-W384", "depth": 4, "hidden_dim": 384, "dropout": 0.30, "text_dropout": 0.40, "text_wd": 5e-3, "lr": 8e-4, "epochs": 35, "patience": 8},
        {"name": "Depth6-W384", "depth": 6, "hidden_dim": 384, "dropout": 0.35, "text_dropout": 0.40, "text_wd": 8e-3, "lr": 6e-4, "epochs": 35, "patience": 8},
        {"name": "Depth4-W512", "depth": 4, "hidden_dim": 512, "dropout": 0.35, "text_dropout": 0.45, "text_wd": 8e-3, "lr": 6e-4, "epochs": 35, "patience": 8},
    ]

    best_cfg = configs[0]
    best_score = 1e18
    total_steps = len(configs) * 2
    step = 0
    t_tune = time.time()

    for cfg in configs:
        fold_scores = []
        for f_idx in [0, 1]:
            tr_idx, va_idx, prep = prepared_folds[f_idx]
            va_log_rmse, _, _, best_ep = train_one_fold(
                f_idx, prep, y_log[tr_idx], y_log[va_idx], y_raw[va_idx], cfg, device
            )
            fold_scores.append(va_log_rmse)
            step += 1
            elapsed = time.time() - t_tune
            eta = elapsed / step * (total_steps - step)
            logger.info(
                f"  [DeepMM调参 {step}/{total_steps} ({step/total_steps*100:5.1f}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
                f"{cfg['name']} Fold {f_idx} -> BestEpoch={best_ep:2d}, Log-RMSE={va_log_rmse:.5f}"
            )
        mean_s = float(np.mean(fold_scores))
        logger.info(f"  --> [{cfg['name']}] 2折平均 Log-RMSE={mean_s:.5f}")
        if mean_s < best_score:
            best_score = mean_s
            best_cfg = cfg

    logger.info(f"选定最优深层多模态架构: {best_cfg}")

    # 3. 5-Fold 最终训练
    logger.info("========== 3. 最优深层多模态 SwiGLU 网络 5-Fold 最终训练 ==========")
    oof_deep_mm = np.zeros(len(train_clean), dtype=np.float64)
    test_deep_mm = np.zeros(len(test_clean), dtype=np.float64)
    best_epochs = []
    t_final = time.time()

    for fold in range(5):
        tr_idx, va_idx, prep = prepared_folds[fold]
        va_log_rmse, va_pred_log, te_pred_log, best_ep = train_one_fold(
            fold, prep, y_log[tr_idx], y_log[va_idx], y_raw[va_idx],
            best_cfg, device, logger=logger, log_epochs=True,
        )
        oof_deep_mm[va_idx] = np.expm1(va_pred_log)
        test_deep_mm += np.expm1(te_pred_log) / 5.0
        best_epochs.append(best_ep)

        elapsed = time.time() - t_final
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  --> [DeepMM最终训练 {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"BestEpoch={best_ep:2d} | Val Log-RMSE={va_log_rmse:.5f} | Val Raw-RMSE={rmse(y_raw[va_idx], oof_deep_mm[va_idx]):.4f}"
        )

    mm_raw_rmse = rmse(y_raw, oof_deep_mm)
    mm_log_rmse = rmse(y_log, np.log1p(np.clip(oof_deep_mm, 0, None)))
    logger.info("========== 深层多模态 SwiGLU 网络汇总 ==========")
    logger.info(f"旧版浅层 ResMLP Log-RMSE    : 0.48723 | Raw-RMSE: 5543.12")
    logger.info(f"新版深层多模态 SwiGLU Log-RMSE: {mm_log_rmse:.5f} | Raw-RMSE: {mm_raw_rmse:.4f}")
    logger.info(f"各折最佳 Epoch: {best_epochs}")

    np.save(OUTPUTS_DIR / "oof_deep_mm.npy", oof_deep_mm)
    np.save(OUTPUTS_DIR / "test_deep_mm.npy", test_deep_mm)

    sub = pd.DataFrame({"id": test_clean["id"].values, "price": test_deep_mm})
    sub_path = SUB_DIR / "sub_07_deep_multimodal_nn.csv"
    sub.to_csv(sub_path, index=False)
    logger.info(f"已保存提交文件: {sub_path} | 预测范围: {sub['price'].min():.2f} ~ {sub['price'].max():.2f}")
    logger.info("========== 深层多模态神经网络训练完成 ==========")


if __name__ == "__main__":
    main()