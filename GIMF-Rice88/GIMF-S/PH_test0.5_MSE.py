# 优化版 - GenoOnlyModel (带标准化、残差 MLP、AMP、ReduceLROnPlateau、ensemble)
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr   # 正确导入
import random
import time
import matplotlib.pyplot as plt

# ===================== 设置随机种子 =====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ===================== 初始化 =====================
start_time = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ===================== 路径设置 =====================
geno_train_path = "/rice_dataset/rice_geno/Geno_rice_train.csv"
geno_test_path  = "/rice_dataset/rice_geno/Geno_rice_test.csv"
pheno_train_path= "/rice_dataset/rice_pheno/Pheno_PH_train_replace.csv"
pheno_test_path = "/rice_dataset/rice_pheno/Pheno_PH_test_replace.csv"

os.makedirs("./models", exist_ok=True)
os.makedirs("./results", exist_ok=True)

# ===================== 加载数据 =====================
geno_train = pd.read_csv(geno_train_path, index_col=0)
geno_test  = pd.read_csv(geno_test_path, index_col=0)
pheno_train = pd.read_csv(pheno_train_path)
pheno_test  = pd.read_csv(pheno_test_path)

sample_train = pheno_train["Sample"].values
sample_test  = pheno_test["Sample"].values
y_train = pheno_train["PH"].values.reshape(-1,1)
y_test  = pheno_test["PH"].values.reshape(-1,1)

X_train = geno_train.values
X_test  = geno_test.values

# ===================== 模型定义 =====================
class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.bn  = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.fc1(x)
        out = self.act(out)
        out = self.bn(out)
        out = self.fc2(out)
        out = self.drop(out)
        return x + out

class GenoOnlyModel(nn.Module):
    def __init__(self, geno_dim, hidden_width=512, dropout=0.5, n_res_blocks=2):
        super().__init__()
        self.input_fc = nn.Linear(geno_dim, hidden_width)
        self.input_bn = nn.BatchNorm1d(hidden_width)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        blocks = []
        for _ in range(n_res_blocks):
            blocks.append(ResidualBlock(hidden_width, hidden_width//2 if hidden_width//2>0 else hidden_width, dropout))
        self.res_blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(hidden_width, hidden_width//2),
            nn.GELU(),
            nn.BatchNorm1d(hidden_width//2),
            nn.Dropout(dropout),
            nn.Linear(hidden_width//2, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.input_fc(x)
        out = self.input_bn(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.res_blocks(out)
        out = self.head(out).squeeze(-1)
        return out

# ===================== 工具函数 =====================
def to_dataloader(X, y, batch_size=64, shuffle=True):
    tensor_x = torch.tensor(X, dtype=torch.float32)
    tensor_y = torch.tensor(y, dtype=torch.float32).squeeze()
    return DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=batch_size, shuffle=shuffle, pin_memory=True)

def pearson_corr_torch(y_true, y_pred):
    vx = y_pred - torch.mean(y_pred)
    vy = y_true - torch.mean(y_true)
    denom = (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)))
    if denom == 0:
        return 0.0
    return (torch.sum(vx * vy) / denom).item()

class EarlyStoppingByPCC:
    def __init__(self, patience=40, mode='max'):
        self.patience = patience
        self.best = -np.inf if mode=='max' else np.inf
        self.counter = 0
        self.mode = mode
        self.best_state = None

    def step(self, current, model):
        improved = (current > self.best) if self.mode=='max' else (current < self.best)
        if improved:
            self.best = current
            self.counter = 0
            self.best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

def train_model(model, train_loader, val_X, val_y, epochs=300, lr=1e-3, weight_decay=1e-4, patience=60):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    val_X_tensor = torch.tensor(val_X, dtype=torch.float32).to(device)
    val_y_tensor = torch.tensor(val_y, dtype=torch.float32).to(device)
    earlystop = EarlyStoppingByPCC(patience=patience, mode='max')
    history = {"train_loss": [], "val_loss": [], "val_pcc": []}
    for epoch in range(1, epochs+1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                preds = model(xb)
                loss = criterion(preds, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
            n_batches += 1
        epoch_loss = epoch_loss / max(1, n_batches)
        model.eval()
        with torch.no_grad():
            val_preds = model(val_X_tensor)
            val_loss = criterion(val_preds, val_y_tensor).item()
            val_pcc = pearson_corr_torch(val_y_tensor, val_preds)
        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["val_pcc"].append(val_pcc)
        print(f"Epoch {epoch:03d} | Train Loss: {epoch_loss:.5f} | Val Loss: {val_loss:.5f} | Val PCC: {val_pcc:.5f}")
        scheduler.step(val_loss)
        stop = earlystop.step(val_pcc, model)
        if stop:
            print(f"Early stopping at epoch {epoch} (no improvement in val PCC for {earlystop.patience} epochs).")
            break
    if earlystop.best_state is not None:
        model.load_state_dict(earlystop.best_state)
    return model, history

# ===================== CV 训练 + ensemble =====================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_models = []
fold_histories = []
test_preds_per_fold = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    print(f"\n========== Fold {fold + 1} ==========")
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    scaler_X = StandardScaler().fit(X_tr)
    X_tr_s = scaler_X.transform(X_tr)
    X_val_s = scaler_X.transform(X_val)

    scaler_y = StandardScaler().fit(y_tr)
    y_tr_s = scaler_y.transform(y_tr).reshape(-1)
    y_val_s = scaler_y.transform(y_val).reshape(-1)

    train_loader = to_dataloader(X_tr_s, y_tr_s, batch_size=64, shuffle=True)

    model = GenoOnlyModel(geno_dim=X_train.shape[1], hidden_width=512, dropout=0.5, n_res_blocks=2)
    model, hist = train_model(model, train_loader, X_val_s, y_val_s,
                              epochs=300, lr=1e-3, weight_decay=1e-4, patience=60)

    model_path = f"./models/PH_GenoOnly_model_fold{fold+1}drop0.5_MSE.pth"
    torch.save({
        "model_state": model.state_dict(),
        "scaler_X": scaler_X,
        "scaler_y": scaler_y
    }, model_path)
    print(f"Saved fold model to {model_path}")

    fold_models.append((model, scaler_X, scaler_y))
    fold_histories.append(hist)

    # 测试集预测
    X_test_fold_s = scaler_X.transform(X_test)
    model.eval()
    with torch.no_grad():
        preds_s = model(torch.tensor(X_test_fold_s, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1,1)
    preds_inv = scaler_y.inverse_transform(preds_s).reshape(-1)
    test_preds_per_fold.append(preds_inv)

# Ensemble 评估
ensemble_preds = np.mean(np.stack(test_preds_per_fold, axis=0), axis=0)
df_ensemble = pd.DataFrame({"Sample": sample_test, "True_PH": y_test.reshape(-1), "Pred_PH": ensemble_preds})
df_ensemble.to_csv("./results/ensemble_test_prediction_PH_drop0.5_MSE.csv", index=False)

# 计算 ensemble 的 PCC 和 MSE
ensemble_pcc, _ = pearsonr(y_test.reshape(-1), ensemble_preds)
ensemble_mse = mean_squared_error(y_test.reshape(-1), ensemble_preds)
print(f"\nEnsemble Test PCC: {ensemble_pcc:.4f}, MSE: {ensemble_mse:.4f}")

# 单独评估每折模型
for i, preds in enumerate(test_preds_per_fold):
    pcc, _ = pearsonr(y_test.reshape(-1), preds)
    mse = mean_squared_error(y_test.reshape(-1), preds)
    print(f"Fold {i+1} -> PCC: {pcc:.4f}, MSE: {mse:.4f}")

# 保存训练曲线
if len(fold_histories) > 0:
    hist = fold_histories[0]
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(hist["train_loss"], label="train_loss")
    plt.plot(hist["val_loss"], label="val_loss")
    plt.title("Loss (Fold 1)")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(hist["val_pcc"], label="val_pcc")
    plt.title("Val PCC (Fold 1)")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./results/PH_training_summary_cv_fold1_geno_only_improved_drop0.5_MSE.png")
    print("Saved training plots.")

print(f"Total runtime: {time.time() - start_time:.2f}s")