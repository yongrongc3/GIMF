# 优化版 - GenoOnlyModel (带标准化、残差 MLP、AMP、ReduceLROnPlateau、ensemble)
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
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
    # 在追求可重复性时使用 deterministic=True；在追求速度时设为 False 并开启 benchmark=True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ===================== 初始化 =====================
start_time = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ===================== 路径设置（按需修改） =====================
GENO_PATH = "maize_dataset/maize_encoded_genotype_5831_91156.csv"
PHENO_PATH = "maize_dataset/phenotype/Ncii_2015_blup_hybrids_cleaned.txt"
TRAIN_IDS_PATH = "maize_dataset/train_samples.csv"
TEST_IDS_PATH = "maize_dataset/test_samples.csv"
os.makedirs("./models", exist_ok=True)
os.makedirs("./results", exist_ok=True)
# ------------------ 读样本 id 的小工具（兼容有无 header） ------------------
def read_sample_list(path):
    df = pd.read_csv(path, header=0)
    if 'Sample' in df.columns:
        return df['Sample'].astype(str).tolist()
    else:
        # 采用第一列
        return df.iloc[:,0].astype(str).tolist()

train_ids = read_sample_list(TRAIN_IDS_PATH)
test_ids  = read_sample_list(TEST_IDS_PATH)
print(f"Loaded {len(train_ids)} train IDs, {len(test_ids)} test IDs.")

# ------------------ 读取表型（更鲁棒：尝试制表符分割，否则默认） ------------------
try:
    pheno_df = pd.read_csv(PHENO_PATH, sep='\t', engine='python')
except Exception:
    pheno_df = pd.read_csv(PHENO_PATH)

# 确保有 Sample 和 DTT 两列；否则尝试自动重命名第一/第二列
if 'Sample' not in pheno_df.columns:
    pheno_df = pheno_df.rename(columns={pheno_df.columns[0]: 'Sample'})
if 'DTT' not in pheno_df.columns:
    # 如果没显式 DTT，尝试把第二列当作目标
    pheno_df = pheno_df.rename(columns={pheno_df.columns[1]: 'DTT'})

pheno_df['Sample'] = pheno_df['Sample'].astype(str)

# ------------------ 读取基因型（自动判断样本在行还是列） ------------------
geno_df = pd.read_csv(GENO_PATH, index_col=0)
# index/columns 都转成 str 以便匹配
geno_df.index = geno_df.index.astype(str)
geno_df.columns = geno_df.columns.astype(str)

# 如果 train/test id 主要存在于 columns 而不是 index -> 转置
ids_union = set(train_ids) | set(test_ids)
if len(ids_union & set(geno_df.index)) == 0 and len(ids_union & set(geno_df.columns)) > 0:
    print("Detected samples in genotype file columns -> transposing genotype matrix.")
    geno_df = geno_df.T
    geno_df.index = geno_df.index.astype(str)

# 强制把非数字转换为 numeric（缺失填 0），根据需要你也可以用其他填补策略
geno_df = geno_df.apply(pd.to_numeric, errors='coerce').fillna(0.0)

# ------------------ 交叉检查并按 sample id 顺序构建训练/测试集 ------------------
# 只保留在基因型和表型中都存在的样本
pheno_indexed = pheno_df.set_index('Sample')
train_samples = [s for s in train_ids if (s in geno_df.index) and (s in pheno_indexed.index)]
test_samples  = [s for s in test_ids  if (s in geno_df.index) and (s in pheno_indexed.index)]

missing_in_geno_train = [s for s in train_ids if s not in geno_df.index]
missing_in_pheno_train = [s for s in train_ids if s not in pheno_indexed.index]
missing_in_geno_test  = [s for s in test_ids  if s not in geno_df.index]
missing_in_pheno_test = [s for s in test_ids  if s not in pheno_indexed.index]

if missing_in_geno_train or missing_in_pheno_train or missing_in_geno_test or missing_in_pheno_test:
    print("Warning: some sample IDs are missing. Summaries (showing up to 10 each):")
    print(" missing_in_geno_train:", missing_in_geno_train[:10])
    print(" missing_in_pheno_train:", missing_in_pheno_train[:10])
    print(" missing_in_geno_test:", missing_in_geno_test[:10])
    print(" missing_in_pheno_test:", missing_in_pheno_test[:10])

print(f"Final train samples used: {len(train_samples)}, test samples used: {len(test_samples)}")

if len(train_samples) == 0 or len(test_samples) == 0:
    raise ValueError("No train/test samples available after intersection. 请检查 sample id 文件 与 基因/表型文件 中的样本命名是否一致。")

# 构造 X/y（保证 order 一致）
X_train = geno_df.loc[train_samples].values.astype(np.float32)   # shape (n_train, n_markers)
X_test  = geno_df.loc[test_samples].values.astype(np.float32)
y_train = pheno_indexed.loc[train_samples, 'DTT'].values.astype(np.float32).reshape(-1,1)
y_test  = pheno_indexed.loc[test_samples,  'DTT'].values.astype(np.float32).reshape(-1,1)

sample_train = np.array(train_samples)
sample_test  = np.array(test_samples)

print("X_train shape:", X_train.shape, "y_train shape:", y_train.shape)
print("X_test shape: ", X_test.shape,  "y_test shape: ", y_test.shape)

# ===================== 模型定义：Residual MLP with BatchNorm & GELU =====================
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
        # BatchNorm expects (N, C); if hidden_dim==1 BatchNorm1d will error for small batches -> keep dims >1
        out = self.bn(out)
        out = self.fc2(out)
        out = self.drop(out)
        return x + out  # residual

class GenoOnlyModel(nn.Module):
    def __init__(self, geno_dim, hidden_width=512, dropout=0.3, n_res_blocks=2):
        super().__init__()
        self.input_fc = nn.Linear(geno_dim, hidden_width)
        self.input_bn = nn.BatchNorm1d(hidden_width)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        # stack residual blocks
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
    tensor_y = torch.tensor(y, dtype=torch.float32).squeeze()  # shape (N,)
    return DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=batch_size, shuffle=shuffle, pin_memory=True)

def pearson_corr_torch(y_true, y_pred):
    # y_true, y_pred are torch tensors (same device)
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

# ===================== 训练函数（含 AMP、scheduler、grad clip） =====================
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
            # gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1

        epoch_loss = epoch_loss / max(1, n_batches)

        # validation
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

        # early stopping by PCC
        stop = earlystop.step(val_pcc, model)
        if not stop:
            best_epoch = epoch
        else:
            print(f"Early stopping at epoch {epoch} (no improvement in val PCC for {earlystop.patience} epochs).")
            break

    # load best state
    if earlystop.best_state is not None:
        model.load_state_dict(earlystop.best_state)
    return model, history

def evaluate_and_save(model, X, y, sample_names, scaler_y=None, prefix="test"):
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        preds = model(X_tensor).cpu().numpy().reshape(-1,1)
    # 如果提供了 scaler_y（用于反变换），反标准化预测与真实值
    if scaler_y is not None:
        preds_inv = scaler_y.inverse_transform(preds).reshape(-1)
        y_inv = scaler_y.inverse_transform(y.reshape(-1,1)).reshape(-1)
    else:
        preds_inv = preds.reshape(-1)
        y_inv = y.reshape(-1)
    df = pd.DataFrame({"Sample": sample_names, "True_DTT": y_inv, "Pred_DTT": preds_inv})
    df.to_csv(f"./results/{prefix}_DTT_prediction.csv", index=False)

    # Pearson
    vx = preds_inv - preds_inv.mean()
    vy = y_inv - y_inv.mean()
    denom = np.sqrt((vx**2).sum() * (vy**2).sum())
    pcc = 0.0 if denom == 0 else (vx*vy).sum() / denom
    print(f"{prefix} PCC: {pcc:.4f}")
    return pcc, df

# ===================== CV 训练 + ensemble =====================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_models = []
fold_histories = []
test_preds_per_fold = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    print(f"\n========== Fold {fold + 1} ==========")
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # 标准化（仅用训练集fit，避免泄漏）
    scaler_X = StandardScaler().fit(X_tr)
    X_tr_s = scaler_X.transform(X_tr)
    X_val_s = scaler_X.transform(X_val)
    X_test_s = StandardScaler().fit(X_train).transform(X_test)  # 注意：这里为了ensemble一致性，也可以用全训练集fit后再transform测试集，下面做演示用更稳妥的策略

    # 标准化目标（y）
    scaler_y = StandardScaler().fit(y_tr)  # fit on train y
    y_tr_s = scaler_y.transform(y_tr).reshape(-1)
    y_val_s = scaler_y.transform(y_val).reshape(-1)
    y_test_s = scaler_y.transform(y_test).reshape(-1)  # 用于测试评估在标准化空间（最终会反变换）

    train_loader = to_dataloader(X_tr_s, y_tr_s, batch_size=64, shuffle=True)

    model = GenoOnlyModel(geno_dim=X_train.shape[1], hidden_width=512, dropout=0.3, n_res_blocks=2)
    model, hist = train_model(model, train_loader, X_val_s, y_val_s,
                              epochs=300, lr=1e-3, weight_decay=1e-4, patience=60)

    # 保存模型与 scaler（方便后续加载与预测）
    model_path = f"./models/DTT_GenoOnly_model_fold{fold+1}.pth"
    torch.save({
        "model_state": model.state_dict(),
        "scaler_X": scaler_X,
        "scaler_y": scaler_y
    }, model_path)
    print(f"Saved fold model to {model_path}")

    fold_models.append((model, scaler_X, scaler_y))
    fold_histories.append(hist)

    # 在测试集上得到预测（先 transform，再 predict，反变换）
    X_test_fold_s = scaler_X.transform(X_test)
    model.eval()
    with torch.no_grad():
        preds_s = model(torch.tensor(X_test_fold_s, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1,1)
    preds_inv = scaler_y.inverse_transform(preds_s).reshape(-1)
    test_preds_per_fold.append(preds_inv)

# 计算并保存 ensemble（平均）预测
ensemble_preds = np.mean(np.stack(test_preds_per_fold, axis=0), axis=0)  # shape (n_test,)
df_ensemble = pd.DataFrame({"Sample": sample_test, "True_DTT": y_test.reshape(-1), "Pred_DTT": ensemble_preds})
df_ensemble.to_csv("./results/ensemble_test_prediction_DTT.csv", index=False)
vx = ensemble_preds - ensemble_preds.mean()
vy = y_test.reshape(-1) - y_test.reshape(-1).mean()
ensemble_pcc = 0.0 if (np.sqrt((vx**2).sum() * (vy**2).sum())==0) else (vx*vy).sum() / (np.sqrt((vx**2).sum() * (vy**2).sum()))
print(f"\nEnsemble Test PCC (mean of folds): {ensemble_pcc:.4f}")

# 还可单独评估每折模型在测试集上的 PCC
for i, preds in enumerate(test_preds_per_fold):
    vx = preds - preds.mean()
    vy = y_test.reshape(-1) - y_test.reshape(-1).mean()
    pcc = 0.0 if (np.sqrt((vx**2).sum() * (vy**2).sum())==0) else (vx*vy).sum() / (np.sqrt((vx**2).sum() * (vy**2).sum()))
    print(f"Fold {i+1} Test PCC: {pcc:.4f}")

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
    plt.savefig("./results/DTT_training_summary_cv_fold1_geno_only_improved.png")
    print("Saved training plots.")

print(f"Total runtime: {time.time() - start_time:.2f}s")
