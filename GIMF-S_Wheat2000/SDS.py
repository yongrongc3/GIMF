# 优化版 - GenoOnlyModel (带标准化、残差 MLP、AMP、ReduceLROnPlateau、ensemble)
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error   # 新增：导入 MSE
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

# ===================== 路径设置（按需修改） =====================
GENO_PATH = "wheat_dataset/Genotype_Top33709_Encode01.csv"
PHENO_PATH = ".wheat_dataset/QUALITY.csv"
TRAIN_IDS_PATH = "wheat_dataset/train_ids.csv"
TEST_IDS_PATH = "wheat_dataset/test_ids.csv"
os.makedirs("./models", exist_ok=True)
os.makedirs("./results", exist_ok=True)
geno_df = pd.read_csv(GENO_PATH, index_col=0)
geno_df.index = geno_df.index.astype(str)

pheno_df = pd.read_csv(PHENO_PATH)
if 'GID' in pheno_df.columns and 'Sample' not in pheno_df.columns:
    pheno_df = pheno_df.rename(columns={'GID': 'Sample'})
if 'Sample' not in pheno_df.columns:
    raise ValueError(f"PH.csv 缺少 'GID' 或 'Sample' 列，当前列名: {pheno_df.columns.tolist()}")
pheno_df['Sample'] = pheno_df['Sample'].astype(str)
pheno_df['SDS'] = pd.to_numeric(pheno_df['SDS'], errors='coerce')

train_ids = pd.read_csv(TRAIN_IDS_PATH, header=None, dtype=str)[0].str.strip().tolist()
test_ids = pd.read_csv(TEST_IDS_PATH, header=None, dtype=str)[0].str.strip().tolist()

print(f"Loaded geno: {geno_df.shape}, pheno: {pheno_df.shape}, #train ids: {len(train_ids)}, #test ids: {len(test_ids)}")

# 对齐函数
def subset_and_align(geno_df, pheno_df, ids, set_name="train"):
    ids = [str(i).strip() for i in ids]
    geno_index_set = set(geno_df.index)
    pheno_index_set = set(pheno_df['Sample'].values)

    missing_in_geno = [i for i in ids if i not in geno_index_set]
    missing_in_pheno = [i for i in ids if i not in pheno_index_set]

    if missing_in_geno:
        print(f"[Warning] {set_name} ids missing in genotype ({len(missing_in_geno)}): sample examples: {missing_in_geno[:5]}")
    if missing_in_pheno:
        print(f"[Warning] {set_name} ids missing in phenotype ({len(missing_in_pheno)}): sample examples: {missing_in_pheno[:5]}")

    common_ids = [i for i in ids if (i in geno_index_set and i in pheno_index_set)]
    if len(common_ids) == 0:
        raise ValueError(f"No common {set_name} IDs found between genotype and phenotype.")

    geno_sub = geno_df.loc[common_ids].astype(float)
    pheno_sub = pheno_df.set_index('Sample').loc[common_ids].reset_index()

    return geno_sub, pheno_sub

geno_train, pheno_train = subset_and_align(geno_df, pheno_df, train_ids, set_name="train")
geno_test, pheno_test = subset_and_align(geno_df, pheno_df, test_ids, set_name="test")

sample_train = pheno_train['Sample'].values
sample_test = pheno_test['Sample'].values
y_train = pheno_train['SDS'].astype(float).values
y_test = pheno_test['SDS'].astype(float).values

X_train = geno_train.values
X_test = geno_test.values

print(f"After alignment: X_train {X_train.shape}, y_train {y_train.shape}, X_test {X_test.shape}, y_test {y_test.shape}")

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
    def __init__(self, geno_dim, hidden_width=512, dropout=0.4, n_res_blocks=2):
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

# ===================== 训练函数 =====================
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

    best_epoch = 0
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
        if not stop:
            best_epoch = epoch
        else:
            print(f"Early stopping at epoch {epoch}.")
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

    # 注意：y 需要 reshape 成 (n,1)
    scaler_y = StandardScaler().fit(y_tr.reshape(-1, 1))
    y_tr_s = scaler_y.transform(y_tr.reshape(-1, 1)).reshape(-1)
    y_val_s = scaler_y.transform(y_val.reshape(-1, 1)).reshape(-1)
    y_test_s = scaler_y.transform(y_test.reshape(-1, 1)).reshape(-1)

    train_loader = to_dataloader(X_tr_s, y_tr_s, batch_size=64, shuffle=True)

    model = GenoOnlyModel(geno_dim=X_train.shape[1], hidden_width=512, dropout=0.4, n_res_blocks=2)
    model, hist = train_model(model, train_loader, X_val_s, y_val_s,
                              epochs=300, lr=1e-3, weight_decay=1e-4, patience=60)

    model_path = f"./models/SDS_GenoOnly_model_fold{fold+1}_drop0.4.pth"
    torch.save({"model_state": model.state_dict(), "scaler_X": scaler_X, "scaler_y": scaler_y}, model_path)
    print(f"Saved fold model to {model_path}")

    fold_models.append((model, scaler_X, scaler_y))
    fold_histories.append(hist)

    X_test_fold_s = scaler_X.transform(X_test)
    model.eval()
    with torch.no_grad():
        preds_s = model(torch.tensor(X_test_fold_s, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1,1)
    preds_inv = scaler_y.inverse_transform(preds_s).reshape(-1)
    test_preds_per_fold.append(preds_inv)

# ===================== 测试集评估（增加 MSE） =====================
ensemble_preds = np.mean(np.stack(test_preds_per_fold, axis=0), axis=0)
df_ensemble = pd.DataFrame({"Sample": sample_test, "True_SDS": y_test.reshape(-1), "Pred_SDS": ensemble_preds})
df_ensemble.to_csv("./results/ensemble_test_prediction_SDS.csv", index=False)

# 计算 ensemble 的 PCC 和 MSE
vx = ensemble_preds - ensemble_preds.mean()
vy = y_test.reshape(-1) - y_test.reshape(-1).mean()
ensemble_pcc = 0.0 if (np.sqrt((vx**2).sum() * (vy**2).sum())==0) else (vx*vy).sum() / (np.sqrt((vx**2).sum() * (vy**2).sum()))
ensemble_mse = mean_squared_error(y_test.reshape(-1), ensemble_preds)
print(f"\nEnsemble Test PCC: {ensemble_pcc:.4f}, MSE: {ensemble_mse:.4f}")

# 单独评估每折模型在测试集上的 PCC 和 MSE
for i, preds in enumerate(test_preds_per_fold):
    vx = preds - preds.mean()
    vy = y_test.reshape(-1) - y_test.reshape(-1).mean()
    pcc = 0.0 if (np.sqrt((vx**2).sum() * (vy**2).sum())==0) else (vx*vy).sum() / (np.sqrt((vx**2).sum() * (vy**2).sum()))
    mse = mean_squared_error(y_test.reshape(-1), preds)
    print(f"Fold {i+1} -> PCC: {pcc:.4f}, MSE: {mse:.4f}")

# 保存训练曲线图（示例：fold 1）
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
    plt.savefig("./results/SDS_training_summary_fold1.png")
    print("Saved training plots.")

print(f"Total runtime: {time.time() - start_time:.2f}s")