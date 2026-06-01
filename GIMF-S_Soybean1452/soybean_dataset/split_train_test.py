import pandas as pd
from sklearn.model_selection import train_test_split

phenotype_file = "../Phenotype/BLUP_results/morphological_SCC_vote.csv"
pheno_df = pd.read_csv(phenotype_file)  # 用实际分隔符

sample_col = "accession"  # 根据实际列名修改
samples = pheno_df[sample_col].tolist()

# 总数
n = len(samples)
print(f"样本总数：{n}")
# 向下取整计算测试集大小
test_size = n // 5   # 等价于 floor(n * 0.2)

# 按照整数划分
train_samples, test_samples = train_test_split(
    samples, test_size=test_size, random_state=42
)
# 保存划分结果
pd.DataFrame(train_samples, columns=[sample_col]).to_csv("morphological_train_samples.csv", index=False)
pd.DataFrame(test_samples, columns=[sample_col]).to_csv("morphological_test_samples.csv", index=False)
print("训练样本数量:", len(train_samples))
print("测试样本数量:", len(test_samples))
