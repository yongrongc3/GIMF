import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

# ===================== 设备 & 路径（和训练脚本完全一致） =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据路径（完全沿用训练脚本）
GENO_PATH = "maize_dataset/maize_encoded_genotype_5831_91156.csv"
PHENO_PATH = "maize_dataset/Ncii_2015_blup_hybrids_cleaned.txt"
TEST_IDS_PATH = "maize_dataset/test_samples.csv"

# 模型路径（训练时保存的路径）
MODEL_DIR = "./models"
RESULT_DIR = "./test_results"
os.makedirs(RESULT_DIR, exist_ok=True)

# ===================== 工具函数 =====================
def read_sample_list(path):
    df = pd.read_csv(path, header=0)
    if 'Sample' in df.columns:
        return df['Sample'].astype(str).tolist()
    else:
        return df.iloc[:, 0].astype(str).tolist()

# ===================== 模型结构（和训练完全一样） =====================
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
            blocks.append(ResidualBlock(hidden_width, hidden_width//2 if hidden_width//2>0 else hidden_width, dropout))
        self.res_blocks = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Linear(hidden_width, hidden_width//2),
            nn.GELU(),
            nn.BatchNorm1d(hidden_width//2),
            nn.Dropout(dropout),
            nn.Linear(hidden_width//2, 1)
        )

    def forward(self, x):
        out = self.input_fc(x)
        out = self.input_bn(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.res_blocks(out)
        out = self.head(out).squeeze(-1)
        return out

# ===================== 加载测试集 =====================
print("Loading test data...")
test_ids = read_sample_list(TEST_IDS_PATH)

# 表型
try:
    pheno_df = pd.read_csv(PHENO_PATH, sep='\t', engine='python')
except:
    pheno_df = pd.read_csv(PHENO_PATH)

if 'Sample' not in pheno_df.columns:
    pheno_df.rename(columns={pheno_df.columns[0]: 'Sample'}, inplace=True)
if 'DTT' not in pheno_df.columns:
    pheno_df.rename(columns={pheno_df.columns[1]: 'DTT'}, inplace=True)

pheno_df['Sample'] = pheno_df['Sample'].astype(str)
pheno_indexed = pheno_df.set_index('Sample')

# 基因型
geno_df = pd.read_csv(GENO_PATH, index_col=0)
geno_df.index = geno_df.index.astype(str)
ids_in_test = set(test_ids)

if len(ids_in_test & set(geno_df.index)) == 0 and len(ids_in_test & set(geno_df.columns)) > 0:
    geno_df = geno_df.T
    geno_df.index = geno_df.index.astype(str)

geno_df = geno_df.apply(pd.to_numeric, errors='coerce').fillna(0.0)

# 对齐样本
test_samples = [s for s in test_ids if s in geno_df.index and s in pheno_indexed.index]
print(f"Valid test samples: {len(test_samples)}")

X_test = geno_df.loc[test_samples].values.astype(np.float32)
y_test = pheno_indexed.loc[test_samples, 'DTT'].values.astype(np.float32)
sample_test = np.array(test_samples)

# ===================== 加载 5 个 fold 模型并预测 =====================
fold_preds = []
results = []

for fold in range(1, 6):
    # ✅ 这里是训练时保存的模型路径，100% 匹配
    model_path = f"./models/DTT_GenoOnly_model_fold{fold}.pth"

    if not os.path.exists(model_path):
        print(f"模型不存在: {model_path}")
        continue

    print(f"\n=== Loading Fold {fold} ===")
    checkpoint = torch.load(model_path, map_location=device)

    scaler_X = checkpoint["scaler_X"]
    scaler_y = checkpoint["scaler_y"]

    model = GenoOnlyModel(geno_dim=X_test.shape[1])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    # 预测
    X_test_scaled = scaler_X.transform(X_test)
    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_test_scaled, dtype=torch.float32).to(device)).cpu().numpy()

    pred = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
    fold_preds.append(pred)

    # 计算指标
    pcc, _ = pearsonr(y_test, pred)
    mse = mean_squared_error(y_test, pred)

    results.append({
        "Fold": f"Fold_{fold}",
        "PCC": round(pcc, 6),
        "MSE": round(mse, 6)
    })
    print(f"Fold {fold} | PCC = {pcc:.4f} | MSE = {mse:.4f}")

# ===================== 5 折均值 Pred_Avg =====================
pred_avg = np.mean(np.array(fold_preds), axis=0)
pcc_avg, _ = pearsonr(y_test, pred_avg)
mse_avg = mean_squared_error(y_test, pred_avg)

results.append({
    "Fold": "Pred_Avg",
    "PCC": round(pcc_avg, 6),
    "MSE": round(mse_avg, 6)
})

print("\n=== 5-Fold Average ===")
print(f"PCC = {pcc_avg:.4f} | MSE = {mse_avg:.4f}")

# ===================== 保存预测结果 =====================
pred_df = pd.DataFrame({
    "Sample": sample_test,
    "True_DTT": y_test,
    "Fold_1_Pred": fold_preds[0],
    "Fold_2_Pred": fold_preds[1],
    "Fold_3_Pred": fold_preds[2],
    "Fold_4_Pred": fold_preds[3],
    "Fold_5_Pred": fold_preds[4],
    "Pred_Avg": pred_avg
})
pred_df.to_csv(os.path.join(RESULT_DIR, "DTT_test_all_fold_predictions.csv"), index=False)

# ===================== 保存指标 =====================
res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(RESULT_DIR, "DTT_test_PCC_MSE_results.csv"), index=False)

print("\n✅ 测试完成！结果已保存：")
print("1. ./test_results/DTT_test_all_fold_predictions.csv")
print("2. ./test_results/DTT_test_PCC_MSE_results.csv")