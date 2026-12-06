# Archived competition code: only input paths adapted; model errors retained.
# Diagnostic use only: same-year targets are included in input features.
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "official"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 确保路径正确
athletes_df = pd.read_csv(DATA_DIR / ("summerOly_athletes.csv" if (DATA_DIR / "summerOly_athletes.csv").exists() else "summerOly_athletes.csv.gz"))
hosts_df = pd.read_csv(DATA_DIR / "summerOly_hosts.csv")
medals_df = pd.read_csv(DATA_DIR / "summerOly_medal_counts.csv")
events_df = pd.read_csv(DATA_DIR / "summerOly_programs.csv", encoding='ISO-8859-1')

# 数据预处理
medals_df = medals_df[['Rank', 'NOC', 'Gold', 'Total', 'Year']]
athletes_gold = athletes_df[athletes_df['Medal'] == 'Gold'].groupby(['NOC', 'Year']).size().reset_index(name='Gold')
athletes_total = athletes_df.groupby(['NOC', 'Year']).size().reset_index(name='Total')

country_medals = pd.merge(medals_df, athletes_gold, on=['NOC', 'Year'], how='left')
country_medals = pd.merge(country_medals, athletes_total, on=['NOC', 'Year'], how='left')
country_medals.rename(columns={'Gold_x': 'Gold', 'Total_x': 'Total'}, inplace=True)

# 特征工程
X = country_medals[['Year', 'Gold', 'Total']]
y_gold = country_medals['Gold']
y_total = country_medals['Total']

# 划分训练集和测试集
X_train, X_test, y_train_gold, y_test_gold = train_test_split(X, y_gold, test_size=0.2, random_state=42)
X_train, X_test, y_train_total, y_test_total = train_test_split(X, y_total, test_size=0.2, random_state=42)

# 特征缩放
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 定义n_estimators的范围
n_estimators_range = range(50, 351, 50)

mae_gold_xgb_list = []
r2_gold_xgb_list = []
mae_total_xgb_list = []
r2_total_xgb_list = []

# 遍历n_estimators
for n_estimators in n_estimators_range:
    xgb_gold = XGBRegressor(objective='reg:squarederror', n_estimators=n_estimators, random_state=42)
    xgb_gold.fit(X_train_scaled, y_train_gold)
    y_pred_gold_xgb = xgb_gold.predict(X_test_scaled)

    mae_gold_xgb = mean_absolute_error(y_test_gold, y_pred_gold_xgb)
    r2_gold_xgb = r2_score(y_test_gold, y_pred_gold_xgb)

    mae_gold_xgb_list.append(mae_gold_xgb)
    r2_gold_xgb_list.append(r2_gold_xgb)

    xgb_total = XGBRegressor(objective='reg:squarederror', n_estimators=n_estimators, random_state=42)
    xgb_total.fit(X_train_scaled, y_train_total)
    y_pred_total_xgb = xgb_total.predict(X_test_scaled)

    mae_total_xgb = mean_absolute_error(y_test_total, y_pred_total_xgb)
    r2_total_xgb = r2_score(y_test_total, y_pred_total_xgb)

    mae_total_xgb_list.append(mae_total_xgb)
    r2_total_xgb_list.append(r2_total_xgb)

# 绘图
plt.figure(figsize=(14, 6))

# MAE图
plt.subplot(1, 2, 1)
plt.plot(n_estimators_range, mae_gold_xgb_list, marker='o', label='MAE Gold', color='blue')
plt.plot(n_estimators_range, mae_total_xgb_list, marker='o', label='MAE Total', color='cyan')
plt.title('XGBoost MAE vs n_estimators', fontsize=16)
plt.xlabel('n_estimators', fontsize=14)
plt.ylabel('MAE', fontsize=14)
plt.xticks(n_estimators_range)
plt.legend()
plt.grid(True)

# R²图
plt.subplot(1, 2, 2)
plt.plot(n_estimators_range, r2_gold_xgb_list, marker='o', label='R2 Gold', color='blue')
plt.plot(n_estimators_range, r2_total_xgb_list, marker='o', label='R2 Total', color='cyan')
plt.title('XGBoost R² vs n_estimators', fontsize=16)
plt.xlabel('n_estimators', fontsize=14)
plt.ylabel('R²', fontsize=14)
plt.xticks(n_estimators_range)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
