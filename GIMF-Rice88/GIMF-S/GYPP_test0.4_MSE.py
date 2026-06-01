# ===================== 测试脚本：加载已训练的 GenoOnlyModel 并计算 PCC + MSE =====================
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import time


# ===================== 设置随机种子（可选） =====================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


set_seed(42)

# ===================== 设备 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ===================== 路径设置（与训练时一致） =====================
geno_test_path = "/rice_dataset/rice_geno/Geno_rice_test.csv"
pheno_test_path = "/rice_dataset/rice_pheno/Pheno_YPP_test_replace.csv"
model_dir = "./models"
result_dir = "./results"
os.makedirs(result_dir, exist_ok=True)

# ===================== 加载测试数据 =====================
geno_test = pd.read_csv(geno_test_path, index_col=0)
pheno_test = pd.read_csv(pheno_test_path)

X_test = geno_test.values  # shape: (n_test, geno_dim)
y_test = pheno_test["YPP"].values.reshape(-1)  # 原始真实值，1D
sample_test = pheno_test["Sample"].values

print(f"Test samples: {X_test.shape[0]}, Geno dimension: {X_test.shape[1]}")


# ===================== 模型定义（必须与训练时完全一致） =====================
class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.bn = nn.BatchNorm1d(hidden_dim)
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
    def __init__(self, geno_dim, hidden_width=512, dropout=0.3, n_res_blocks=2):
        super().__init__()
        self.input_fc = nn.Linear(geno_dim, hidden_width)
        self.input_bn = nn.BatchNorm1d(hidden_width)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        blocks = []
        for _ in range(n_res_blocks):
            blocks.append(
                ResidualBlock(hidden_width, hidden_width // 2 if hidden_width // 2 > 0 else hidden_width, dropout))
        self.res_blocks = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Linear(hidden_width, hidden_width // 2),
            nn.GELU(),
            nn.BatchNorm1d(hidden_width // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_width // 2, 1)
        )

    def forward(self, x):
        out = self.input_fc(x)
        out = self.input_bn(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.res_blocks(out)
        out = self.head(out).squeeze(-1)
        return out


# ===================== 测试参数（必须与训练时一致） =====================
HIDDEN_WIDTH = 512
DROPOUT = 0.3
N_RES_BLOCKS = 2
GENO_DIM = X_test.shape[1]  # 直接从测试数据获取维度

# ===================== 对每个 fold 进行预测并计算指标 =====================
folds = [1, 2, 3, 4, 5]
fold_preds = []  # 存储每个 fold 的预测值（原始尺度）
metrics = []  # 存储每个 fold 的 (PCC, MSE)

print("\n" + "=" * 60)
print("Evaluating each fold model on test set")
print("=" * 60)

for fold in folds:
    # 1. 加载保存的模型和 scaler
    model_path = os.path.join(model_dir, f"YPP_GenoOnly_model_fold{fold}_drop0.4.pth")
    checkpoint = torch.load(model_path, map_location=device)

    # 2. 实例化模型并加载权重
    model = GenoOnlyModel(geno_dim=GENO_DIM, hidden_width=HIDDEN_WIDTH,
                          dropout=DROPOUT, n_res_blocks=N_RES_BLOCKS)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    # 3. 加载该 fold 对应的标准化器
    scaler_X = checkpoint["scaler_X"]  # 基于该 fold 的训练集拟合
    scaler_y = checkpoint["scaler_y"]  # 基于该 fold 的训练集 y 拟合

    # 4. 对测试集进行标准化
    X_test_scaled = scaler_X.transform(X_test)  # shape: (n_test, geno_dim)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

    # 5. 预测
    with torch.no_grad():
        pred_scaled = model(X_test_tensor).cpu().numpy().reshape(-1, 1)  # 标准化空间中的预测
    # 6. 反标准化到原始尺度
    pred_original = scaler_y.inverse_transform(pred_scaled).reshape(-1)

    fold_preds.append(pred_original)

    # 7. 计算 PCC 和 MSE
    pcc, _ = pearsonr(y_test, pred_original)
    mse = mean_squared_error(y_test, pred_original)
    metrics.append((fold, pcc, mse))
    print(f"Fold {fold} -> PCC = {pcc:.4f}, MSE = {mse:.4f}")

# ===================== 集成（ensemble）预测 =====================
ensemble_preds = np.mean(np.stack(fold_preds, axis=0), axis=0)  # shape: (n_test,)
ensemble_pcc, _ = pearsonr(y_test, ensemble_preds)
ensemble_mse = mean_squared_error(y_test, ensemble_preds)

print("\n" + "=" * 60)
print("Ensemble (average of 5 folds) performance")
print("=" * 60)
print(f"Ensemble -> PCC = {ensemble_pcc:.4f}, MSE = {ensemble_mse:.4f}")

# ===================== 保存预测结果 =====================
# 保存每个 fold 的预测以及 ensemble 预测
result_df = pd.DataFrame({"Sample": sample_test, "True_YPP": y_test})
for i, preds in enumerate(fold_preds, start=1):
    result_df[f"Fold{i}_Pred"] = preds
result_df["Ensemble_Pred"] = ensemble_preds
result_df.to_csv(os.path.join(result_dir, "test_predictions_all_folds_YPP.csv"), index=False)

# 保存指标汇总
metrics_df = pd.DataFrame(metrics, columns=["Fold", "PCC", "MSE"])
metrics_df.loc[len(metrics_df)] = ["Ensemble", ensemble_pcc, ensemble_mse]
metrics_df.to_csv(os.path.join(result_dir, "test_metrics_PCC_MSE_YPP.csv"), index=False)

print(f"\n✅ 预测结果已保存至: {result_dir}/test_predictions_all_folds_YPP.csv")
print(f"✅ 指标汇总已保存至: {result_dir}/test_metrics_PCC_MSE_YPP.csv")
# print(f"Total runtime: {time.time() - start_time:.2f}s")