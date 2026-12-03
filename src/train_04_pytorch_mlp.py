import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class TabularResMLP(nn.Module):
    """实体嵌入 + 连续特征残差 MLP（专为表格与多模态语义向量设计）"""
    def __init__(self, cat_dims: list[tuple[int, int]], num_cont: int, hidden_dim: int, dropout: float, init_bias: float):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(vocab_size, emb_dim) for vocab_size, emb_dim in cat_dims])
        total_emb_dim = sum(emb_dim for _, emb_dim in cat_dims)
        in_dim = total_emb_dim + num_cont

        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResBlock(hidden_dim, dropout)
        self.res2 = ResBlock(hidden_dim, dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # 将输出偏置初始化为训练集对数均价，加速稳定收敛
        nn.init.constant_(self.head[-1].bias, init_bias)

    def forward(self, x_cat, x_cont):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [x_cont], dim=1)
        h = self.input_layer(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


def prepare_fold_tensors(X_tr_df: pd.DataFrame, X_va_df: pd.DataFrame, X_te_df: pd.DataFrame):
    cat_cols = [c for c in X_tr_df.columns if c.startswith("cat_id_")]
    cont_cols = [c for c in X_tr_df.columns if not c.startswith("cat_id_")]

    # 1. 类别整数索引与 Embedding 维度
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

    # 2. 连续特征严格在折内填充缺失并标准化（裁剪极端值防梯度爆炸）
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    tr_c = scaler.fit_transform(imputer.fit_transform(X_tr_df[cont_cols].values))
    va_c = scaler.transform(imputer.transform(X_va_df[cont_cols].values))
    te_c = scaler.transform(imputer.transform(X_te_df[cont_cols].values))

    X_tr_cont = np.clip(np.nan_to_num(tr_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    X_va_cont = np.clip(np.nan_to_num(va_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    X_te_cont = np.clip(np.nan_to_num(te_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)

    return cat_dims, X_tr_cat, X_tr_cont, X_va_cat, X_va_cont, X_te_cat, X_te_cont


def train_one_fold(
    fold: int,
    prepared_data,
    y_tr_log: np.ndarray,
    y_va_log: np.ndarray,
    y_va_raw: np.ndarray,
    cfg: dict,
    device: torch.device,
    logger=None,
    log_epochs: bool = False,
):
    seed_everything(42 + fold)
    cat_dims, X_tr_cat, X_tr_cont, X_va_cat, X_va_cont, X_te_cat, X_te_cont = prepared_data

    tr_ds = TensorDataset(
        torch.from_numpy(X_tr_cat),
        torch.from_numpy(X_tr_cont),
        torch.from_numpy(y_tr_log.astype(np.float32)),
    )
    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True)

    va_cat_t = torch.from_numpy(X_va_cat).to(device)
    va_cont_t = torch.from_numpy(X_va_cont).to(device)
    te_cat_t = torch.from_numpy(X_te_cat).to(device)
    te_cont_t = torch.from_numpy(X_te_cont).to(device)

    model = TabularResMLP(
        cat_dims=cat_dims,
        num_cont=X_tr_cont.shape[1],
        hidden_dim=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        init_bias=float(np.mean(y_tr_log)),
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_va_log_rmse = 1e18
    best_va_pred_log = None
    best_state = None
    best_epoch = 0
    patience_cnt = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for b_cat, b_cont, b_y in tr_loader:
            b_cat, b_cont, b_y = b_cat.to(device), b_cont.to(device), b_y.to(device)
            optimizer.zero_grad()
            pred = model(b_cat, b_cont)
            loss = criterion(pred, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item() * len(b_y)
            total_n += len(b_y)
        scheduler.step()

        train_mse = total_loss / total_n

        model.eval()
        with torch.no_grad():
            va_pred_log = np.clip(model(va_cat_t, va_cont_t).cpu().numpy(), 0.0, 14.0)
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
                f"  [MLP Fold {fold}] Epoch {epoch:2d}/{epochs} | Train MSE(log): {train_mse:.5f} | "
                f"Val Log-RMSE: {va_log_rmse:.5f} | Val Raw-RMSE: {va_raw_rmse:.2f} | "
                f"已用 {fmt_time(elapsed)} | 本折剩余 {fmt_time(eta)}"
            )

        if patience_cnt >= cfg["patience"]:
            if log_epochs and logger:
                logger.info(f"  [MLP Fold {fold}] 触发 EarlyStopping (Epoch {epoch}, BestEpoch={best_epoch})")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred_log = np.clip(model(te_cat_t, te_cont_t).cpu().numpy(), 0.0, 14.0)

    return best_va_log_rmse, best_va_pred_log, te_pred_log, best_epoch


def main():
    logger = get_logger("pytorch_mlp", log_dir=LOGS_DIR, log_filename="07_pytorch_mlp.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"PyTorch 版本: {torch.__version__} | 运行设备: {device}")
    if device.type == "cuda":
        logger.info(f"显卡型号: {torch.cuda.get_device_name(0)}")

    logger.info("========== 1. 加载数据与 5-Fold 张量预处理 ==========")
    train_clean = pd.read_pickle(OUTPUTS_DIR / "train_clean.pkl")
    test_clean = pd.read_pickle(OUTPUTS_DIR / "test_clean.pkl")
    y_raw = train_clean["price"].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    with open(OUTPUTS_DIR / "tabular_fold_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    fold_data = cache["fold_data"]

    prepared_folds = []
    for fold, (tr_idx, va_idx, X_tr_df, X_va_df, X_te_df) in enumerate(fold_data):
        prep = prepare_fold_tensors(X_tr_df, X_va_df, X_te_df)
        prepared_folds.append((tr_idx, va_idx, prep))
    logger.info(
        f"5-Fold 深度学习张量准备完毕 -> 类别嵌入列数={len(prepared_folds[0][2][0])}, "
        f"连续特征维度={prepared_folds[0][2][2].shape[1]}"
    )

    # 2. GPU 快速超参数对比（4 组配置 x Fold 0 & Fold 1）
    logger.info("========== 2. PyTorch 超参数调优对比 (4组配置 x 2 Folds = 8步) ==========")
    mlp_configs = [
        {"hidden_dim": 256, "dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-4, "epochs": 45, "patience": 10},
        {"hidden_dim": 384, "dropout": 0.30, "lr": 1e-3, "weight_decay": 2e-4, "epochs": 45, "patience": 10},
        {"hidden_dim": 256, "dropout": 0.20, "lr": 2e-3, "weight_decay": 1e-4, "epochs": 45, "patience": 10},
        {"hidden_dim": 512, "dropout": 0.35, "lr": 8e-4, "weight_decay": 5e-4, "epochs": 45, "patience": 10},
    ]

    best_cfg = mlp_configs[0]
    best_tune_score = 1e18
    total_steps = len(mlp_configs) * 2
    step = 0
    t_tune = time.time()

    for idx_cfg, cfg in enumerate(mlp_configs):
        scores = []
        for f_idx in [0, 1]:
            tr_idx, va_idx, prep = prepared_folds[f_idx]
            va_log_rmse, _, _, best_ep = train_one_fold(
                f_idx, prep, y_log[tr_idx], y_log[va_idx], y_raw[va_idx], cfg, device
            )
            scores.append(va_log_rmse)
            step += 1
            elapsed = time.time() - t_tune
            eta = elapsed / step * (total_steps - step)
            logger.info(
                f"  [MLP调参 {step}/{total_steps} ({step/total_steps*100:5.1f}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
                f"配置{idx_cfg} Fold {f_idx} -> BestEpoch={best_ep:2d}, Log-RMSE={va_log_rmse:.5f}"
            )
        mean_s = float(np.mean(scores))
        logger.info(f"  --> 配置{idx_cfg} {cfg} | 2折平均 Log-RMSE={mean_s:.5f}")
        if mean_s < best_tune_score:
            best_tune_score = mean_s
            best_cfg = cfg

    logger.info(f"PyTorch MLP 选定最优配置: {best_cfg}")

    # 3. 最优配置 5-Fold 最终训练
    logger.info("========== 3. 最优 PyTorch ResMLP 5-Fold 最终训练 ==========")
    oof_mlp = np.zeros(len(train_clean), dtype=np.float64)
    test_mlp = np.zeros(len(test_clean), dtype=np.float64)
    best_epochs = []
    t_final = time.time()

    for fold in range(5):
        tr_idx, va_idx, prep = prepared_folds[fold]
        va_log_rmse, va_pred_log, te_pred_log, best_ep = train_one_fold(
            fold, prep, y_log[tr_idx], y_log[va_idx], y_raw[va_idx],
            best_cfg, device, logger=logger, log_epochs=True,
        )
        oof_mlp[va_idx] = np.expm1(va_pred_log)
        test_mlp += np.expm1(te_pred_log) / 5.0
        best_epochs.append(best_ep)

        elapsed = time.time() - t_final
        eta = elapsed / (fold + 1) * (5 - (fold + 1))
        logger.info(
            f"  --> [MLP最终训练 {fold+1}/5 ({(fold+1)*20:3d}%) | 已用 {fmt_time(elapsed)} | 预计剩余 {fmt_time(eta)}] "
            f"BestEpoch={best_ep:2d} | Val Log-RMSE={va_log_rmse:.5f} | Val Raw-RMSE={rmse(y_raw[va_idx], oof_mlp[va_idx]):.4f}"
        )

    mlp_raw_rmse = rmse(y_raw, oof_mlp)
    mlp_log_rmse = rmse(y_log, np.log1p(np.clip(oof_mlp, 0, None)))
    logger.info("========== PyTorch ResMLP 实验汇总 ==========")
    logger.info(f"5-Fold OOF Log-RMSE : {mlp_log_rmse:.5f}")
    logger.info(f"5-Fold OOF Raw-RMSE : {mlp_raw_rmse:.4f}")
    logger.info(f"各折最佳 Epoch      : {best_epochs}")

    np.save(OUTPUTS_DIR / "oof_mlp.npy", oof_mlp)
    np.save(OUTPUTS_DIR / "test_mlp.npy", test_mlp)

    sub = pd.DataFrame({"id": test_clean["id"].values, "price": test_mlp})
    sub_path = SUB_DIR / "sub_05_mlp.csv"
    sub.to_csv(sub_path, index=False)
    logger.info(f"已保存 PyTorch MLP 提交文件: {sub_path} | 预测范围: {sub['price'].min():.2f} ~ {sub['price'].max():.2f}")
    logger.info("========== PyTorch ResMLP 流水线完成 ==========")


if __name__ == "__main__":
    main()