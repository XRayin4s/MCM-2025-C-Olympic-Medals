# Archived competition code: only input paths adapted; model errors retained.
# Diagnostic use only: same-year targets are included in input features.
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "official"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# 确保路径正确
athletes_df = pd.read_csv(DATA_DIR / ("summerOly_athletes.csv" if (DATA_DIR / "summerOly_athletes.csv").exists() else "summerOly_athletes.csv.gz"))
hosts_df = pd.read_csv(DATA_DIR / "summerOly_hosts.csv")
medals_df = pd.read_csv(DATA_DIR / "summerOly_medal_counts.csv")
programs_df = pd.read_csv(DATA_DIR / "summerOly_programs.csv", encoding='ISO-8859-1')

# 数据预处理
# 合并并清理奖牌数据
medals_df = medals_df[['Rank', 'NOC', 'Gold', 'Total', 'Year']]
athletes_gold = athletes_df[athletes_df['Medal'] == 'Gold'].groupby(['NOC', 'Year']).size().reset_index(name='Gold')
athletes_total = athletes_df.groupby(['NOC', 'Year']).size().reset_index(name='Total')

# 合并数据并处理缺失值
country_medals = pd.merge(medals_df, athletes_gold, on=['NOC', 'Year'], how='left')
country_medals = pd.merge(country_medals, athletes_total, on=['NOC', 'Year'], how='left')

# 重命名列以便清晰
country_medals.rename(columns={'Gold_x': 'Gold', 'Total_x': 'Total'}, inplace=True)

# 特征工程
X = country_medals[['Year', 'Gold', 'Total']]  # 特征
y_gold = country_medals['Gold']  # 目标：金牌数
y_total = country_medals['Total']  # 目标：奖牌总数

# 训练集-测试集分割
X_train, X_test, y_train_gold, y_test_gold = train_test_split(X, y_gold, test_size=0.2, random_state=42)
X_train, X_test, y_train_total, y_test_total = train_test_split(X, y_total, test_size=0.2, random_state=42)

# 特征缩放
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 随机森林模型的超参数调整，仅针对n_estimators
n_estimators_list = [10, 50, 100, 200, 300, 500, 1000]

mae_gold_rf_list = []
mae_total_rf_list = []
r2_gold_rf_list = []
r2_total_rf_list = []

for n_estimators in n_estimators_list:
    rf_gold = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    rf_gold.fit(X_train, y_train_gold)
    y_pred_gold_rf = rf_gold.predict(X_test)
    mae_gold_rf = mean_absolute_error(y_test_gold, y_pred_gold_rf)
    r2_gold_rf = r2_score(y_test_gold, y_pred_gold_rf)
    mae_gold_rf_list.append(mae_gold_rf)
    r2_gold_rf_list.append(r2_gold_rf)

    rf_total = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    rf_total.fit(X_train, y_train_total)
    y_pred_total_rf = rf_total.predict(X_test)
    mae_total_rf = mean_absolute_error(y_test_total, y_pred_total_rf)
    r2_total_rf = r2_score(y_test_total, y_pred_total_rf)
    mae_total_rf_list.append(mae_total_rf)
    r2_total_rf_list.append(r2_total_rf)

# 可视化敏感性分析结果
plt.figure(figsize=(14, 8))

# MAE图
plt.subplot(1, 2, 1)
plt.plot(n_estimators_list, mae_gold_rf_list, label='MAE Gold', marker='o', color='blue', linewidth=2, alpha=0.7, linestyle='-')
plt.plot(n_estimators_list, mae_total_rf_list, label='MAE Total', marker='o', color='cyan', linewidth=2, alpha=0.7, linestyle='-')
plt.xlabel('n_estimators')
plt.ylabel('MAE')
plt.title('RandomForest MAE vs n_estimators')
plt.legend()
plt.grid(True)

# R²图
plt.subplot(1, 2, 2)
plt.plot(n_estimators_list, r2_gold_rf_list, label='R2 Gold', marker='o', color='blue', linewidth=2, alpha=0.7, linestyle='-')
plt.plot(n_estimators_list, r2_total_rf_list, label='R2 Total', marker='o', color='cyan', linewidth=2, alpha=0.7, linestyle='-')
plt.xlabel('n_estimators')
plt.ylabel('R2')
plt.title('RandomForest R2 vs n_estimators')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
