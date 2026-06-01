import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
import time
import random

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
geno_test_path = "/rice_dataset/rice_geno/Geno_rice_test.csv"
pheno_train_path = "/rice_dataset/rice_pheno/Pheno_YPP_train_replace.csv"
pheno_test_path = "/rice_dataset/rice_pheno/Pheno_YPP_test_replace.csv"
img_train_dir = "/rice_dataset/rice_image/new/train"
img_test_dir = "/rice_dataset/rice_image/new/test"
sowing_date = datetime.strptime("2020-05-09", "%Y-%m-%d")


DTH_train_path = "/rice_dataset/rice_pheno/Pheno_DTH_train_replace.csv"
dth_train_info = pd.read_csv(DTH_train_path, usecols=["Sample", "DTH"])
dth_train_dict = dict(zip(dth_train_info["Sample"], dth_train_info["DTH"]))
DTH_test_path = "/rice_dataset/rice_pheno/Pheno_DTH_test_replace.csv"
dth_info = pd.read_csv(DTH_test_path, usecols=["Sample", "DTH"])
dth_dict = dict(zip(dth_info["Sample"], dth_info["DTH"]))

# ===================== 图像特征提取 =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
feature_extractor = nn.Sequential(*list(resnet.children())[:-2]).to(device)
feature_extractor.eval()

def extract_features_with_dates(image_dir, sample_names, heading_days_dict=None):
    features, date_diffs = [], []
    for name in sample_names:
        sample_dir = os.path.join(image_dir, name)
        if not os.path.exists(sample_dir):
            features.append(np.zeros(512))
            date_diffs.append(0)
            continue

        imgs = os.listdir(sample_dir)
        imgs.sort()
        img_feats, img_days = [], []
        for img_name in imgs:
            try:
                date_str = img_name.split("_")[1]
                capture_date = datetime.strptime(date_str, "%Y-%m-%d")
                days_diff = (capture_date - sowing_date).days

                # 如果提供了抽穗天数字典，则跳过抽穗当天及之后的图像
                if heading_days_dict is not None and days_diff >= heading_days_dict.get(name, 9999):
                    continue

                img_path = os.path.join(sample_dir, img_name)
                image = Image.open(img_path).convert("RGB")
                image_tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    feat_map = feature_extractor(image_tensor)
                    feat = F.adaptive_avg_pool2d(feat_map, (1, 1)).view(-1).cpu().numpy()
                    img_feats.append(feat)
                    img_days.append(days_diff)
            except Exception:
                continue

        if img_feats:
            features.append(np.mean(img_feats, axis=0))
            date_diffs.append(np.mean(img_days))
        else:
            features.append(np.zeros(512))
            date_diffs.append(0)
    return np.array(features), np.array(date_diffs).reshape(-1, 1)

# ===================== 加载数据 =====================
geno_train = pd.read_csv(geno_train_path, index_col=0)
geno_test = pd.read_csv(geno_test_path, index_col=0)
pheno_train = pd.read_csv(pheno_train_path)
pheno_test = pd.read_csv(pheno_test_path)

sample_train = pheno_train["Sample"].values
sample_test = pheno_test["Sample"].values
y_train = pheno_train["GYPP"].values
y_test = pheno_test["GYPP"].values

img_train_feats, date_train = extract_features_with_dates(img_train_dir, sample_train, heading_days_dict=dth_train_dict)
img_test_feats, date_test = extract_features_with_dates(img_test_dir, sample_test, heading_days_dict=dth_dict)

X_train = np.concatenate([geno_train.values, img_train_feats, date_train], axis=1)
X_test = np.concatenate([geno_test.values, img_test_feats, date_test], axis=1)

# ===================== 模型定义 =====================
class AttentionFusionModel(nn.Module):
    def __init__(self, geno_dim, img_dim=512, time_dim=1):
        super().__init__()
        self.geno_proj = nn.Linear(geno_dim, 128)
        self.img_proj = nn.Linear(img_dim, 128)
        self.time_proj = nn.Linear(time_dim, 128)
        self.attn_fc = nn.Sequential(
            nn.Linear(3 * 128, 128),
            nn.Tanh(),
            nn.Linear(128, 3),
            nn.Softmax(dim=1)
        )
        self.fusion_fc = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x, return_attn=False):
        geno, img, time = x[:, :-513], x[:, -513:-1], x[:, -1:]
        geno_feat = self.geno_proj(geno)
        img_feat = self.img_proj(img)
        time_feat = self.time_proj(time)
        feats = torch.stack([geno_feat, img_feat, time_feat], dim=1)
        attn_weights = self.attn_fc(feats.view(feats.size(0), -1)).unsqueeze(-1)
        fused_feat = torch.sum(feats * attn_weights, dim=1)
        output = self.fusion_fc(fused_feat)
        if return_attn:
            return output.squeeze(), attn_weights.squeeze(-1)
        else:
            return output.squeeze()

# ===================== 工具函数 =====================
def to_dataloader(X, y, batch_size=32):
    tensor_x = torch.tensor(X, dtype=torch.float32)
    tensor_y = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=batch_size, shuffle=True)

def pearson_corr(y_true, y_pred):
    vx = y_pred - torch.mean(y_pred)
    vy = y_true - torch.mean(y_true)
    return (torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)))).item()

def train_model(model, train_loader, val_X, val_y, epochs=200, lr=1e-3, patience=100):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    val_X_tensor = torch.tensor(val_X, dtype=torch.float32).to(device)
    val_y_tensor = torch.tensor(val_y, dtype=torch.float32).to(device)

    model.to(device)
    best_corr, counter = -1.0, 0
    best_state = model.state_dict()
    history = {"loss": [], "val_pcc": [], "attn_weights": []}

    for epoch in range(epochs):
        model.train()
        epoch_loss, attn_all = 0, []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds, attn = model(xb, return_attn=True)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            attn_all.append(attn.detach().cpu().numpy())

        epoch_attn = np.mean(np.vstack(attn_all), axis=0)
        model.eval()
        with torch.no_grad():
            val_preds = model(val_X_tensor)
            val_pcc = pearson_corr(val_y_tensor, val_preds)

        history["loss"].append(epoch_loss)
        history["val_pcc"].append(val_pcc)
        history["attn_weights"].append(epoch_attn)

        print(f"Epoch {epoch + 1} | Loss: {epoch_loss:.4f} | Val PCC: {val_pcc:.4f} | Attn: {epoch_attn}")

        if val_pcc > best_corr:
            best_corr = val_pcc
            best_state = model.state_dict()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model, history

def evaluate(model, X, y, sample_names, prefix="test"):
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y, dtype=torch.float32).to(device)
    with torch.no_grad():
        preds = model(X_tensor).cpu().numpy()
        true_vals = y_tensor.cpu().numpy()

    vx, vy = preds - np.mean(preds), true_vals - np.mean(true_vals)
    pcc = np.sum(vx * vy) / (np.sqrt(np.sum(vx ** 2)) * np.sqrt(np.sum(vy ** 2)))

    results_df = pd.DataFrame({
        "Sample": sample_names,
        "True_CH": true_vals,
        "Pred_CH": preds
    })
    results_df.to_csv(f"./results/{prefix}_GYPP_prediction_cv_train&test_pre.csv", index=False)

    # 打印预测前几项示例
    print(f"{prefix} PCC: {pcc:.4f}")
    print(f"{prefix} Predictions Sample:")
    print(results_df.head(10).to_string(index=False))

    return pcc
# ===================== 交叉验证训练 =====================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_results = []
all_histories = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    print(f"\n========== Fold {fold + 1} ==========")

    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    train_loader = to_dataloader(X_tr, y_tr)
    model = AttentionFusionModel(geno_dim=geno_train.shape[1])

    model, hist = train_model(model, train_loader, X_val, y_val)
    val_pcc = hist["val_pcc"][-1]
    fold_results.append((model, val_pcc))
    all_histories.append(hist)

    torch.save(model.state_dict(), f"./models/Attenfusion_model_fold{fold+1}_GYPP_train&test_pre.pth")

best_val_pcc = max(fold_results, key=lambda x: x[1])[1]
print(f"\nBest Validation PCC across folds: {best_val_pcc:.4f}")

print("\n===== Test Set Evaluation for Each Fold Model =====")
for i, (model, val_pcc) in enumerate(fold_results):
    print(f"\n--- Fold {i+1} ---")
    test_pcc = evaluate(model, X_test, y_test, sample_test, prefix=f"test_fold{i+1}")
    print(f"Fold {i+1} Test PCC: {test_pcc:.4f}")

# ===================== 测试集评估 =====================
best_model = max(fold_results, key=lambda x: x[1])[0]
pcc = evaluate(best_model, X_test, y_test, sample_test)
torch.save(best_model.state_dict(), "./models/Attenfusion_model_best_cv_GYPP_train&test_pre.pth")

# ===================== 可视化 =====================
hist = all_histories[0]  # 可平均多个 fold
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.plot(hist["loss"])
plt.title("Training Loss (Fold 1)")
plt.xlabel("Epoch")
plt.grid()

plt.subplot(1, 3, 2)
plt.plot(hist["val_pcc"])
plt.title("Validation PCC (Fold 1)")
plt.xlabel("Epoch")
plt.grid()

plt.subplot(1, 3, 3)
attn_weights = np.array(hist["attn_weights"])
plt.plot(attn_weights[:, 0], label="Geno")
plt.plot(attn_weights[:, 1], label="Image")
plt.plot(attn_weights[:, 2], label="Time")
plt.title("Attention Weights (Fold 1)")
plt.xlabel("Epoch")
plt.ylabel("Weight")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("./results/training_summary_cv_fold1_GYPP_train_test_pre.png")
print(f"Total runtime: {time.time() - start_time:.2f}s")
