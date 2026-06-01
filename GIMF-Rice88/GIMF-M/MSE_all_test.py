import os
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

# ===================== 配置参数 =====================
traits = ['PH', 'DTH', 'TKW', 'GYPP']  # 性状列表（根据实际情况修改）
folds = [1, 2, 3, 4, 5]  # fold 列表
input_dir = "./results"  # 存放预测文件的目录（按需修改）
output_file = "./cross_metrics_summary.csv"  # 汇总结果输出文件

# 列名规则：假设 CSV 中真实值列为 f"True_{trait}"，预测列为 f"Pred_{trait}"
# 例如 True_PH, Pred_PH。如果列名不同，请修改下面两行。

results = []

for trait in traits:
    for fold in folds:
        # 构建文件名（根据实际命名规则调整）
        file_name = f"test_fold{fold}_{trait}_prediction_cv.csv"
        file_path = os.path.join(input_dir, file_name)

        if not os.path.exists(file_path):
            print(f"警告：文件不存在 - {file_path}")
            continue

        # 读取 CSV
        df = pd.read_csv(file_path)

        # 提取真实值和预测值列
        true_col = f"True_{trait}"
        pred_col = f"Pred_{trait}"

        if true_col not in df.columns or pred_col not in df.columns:
            print(f"错误：文件 {file_name} 中缺少列 {true_col} 或 {pred_col}")
            continue

        y_true = df[true_col]
        y_pred = df[pred_col]

        # 计算 PCC 和 MSE
        pcc, _ = pearsonr(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)

        results.append({
            "Trait": trait,
            "Fold": fold,
            "PCC": pcc,
            "MSE": mse
        })

        print(f"{trait} Fold{fold} -> PCC = {pcc:.4f}, MSE = {mse:.4f}")

# 保存汇总结果
if results:
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_file, index=False)
    print(f"\n✅ 汇总结果已保存至：{output_file}")
else:
    print("未找到任何有效文件，请检查路径和文件名规则。")