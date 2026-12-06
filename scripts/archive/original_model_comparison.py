# Archived competition code: only input paths adapted; model errors retained.
# Diagnostic use only: same-year targets are included in input features.
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "official"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import RFE

athletes_df = pd.read_csv(DATA_DIR / ("summerOly_athletes.csv" if (DATA_DIR / "summerOly_athletes.csv").exists() else "summerOly_athletes.csv.gz"))
hosts_df = pd.read_csv(DATA_DIR / "summerOly_hosts.csv")
medals_df = pd.read_csv(DATA_DIR / "summerOly_medal_counts.csv")
programs_df = pd.read_csv(DATA_DIR / "summerOly_programs.csv", encoding='ISO-8859-1')

# Data preprocessing
# Merge and clean up medal data
medals_df = medals_df[['Rank', 'NOC', 'Gold', 'Total', 'Year']]
athletes_gold = athletes_df[athletes_df['Medal'] == 'Gold'].groupby(['NOC', 'Year']).size().reset_index(name='Gold')
athletes_total = athletes_df.groupby(['NOC', 'Year']).size().reset_index(name='Total')

# Merge data and handle missing values
country_medals = pd.merge(medals_df, athletes_gold, on=['NOC', 'Year'], how='left')
country_medals = pd.merge(country_medals, athletes_total, on=['NOC', 'Year'], how='left')

# Rename columns for clarity
country_medals.rename(columns={'Gold_x': 'Gold', 'Total_x': 'Total'}, inplace=True)

# Feature engineering
# Using year, previous medal count, and other relevant features for prediction
X = country_medals[['Year', 'Gold', 'Total']]  # Features
y_gold = country_medals['Gold']  # Target: Gold medals
y_total = country_medals['Total']  # Target: Total medals

# Train-test split
X_train, X_test, y_train_gold, y_test_gold = train_test_split(X, y_gold, test_size=0.2, random_state=42)
X_train, X_test, y_train_total, y_test_total = train_test_split(X, y_total, test_size=0.2, random_state=42)

# Feature scaling for XGBoost and linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning for RandomForestRegressor
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_gold = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=rf_gold, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train_gold)

# Train RandomForest model with best hyperparameters
rf_gold_best = grid_search.best_estimator_
rf_gold_best.fit(X_train, y_train_gold)

# Predictions
y_pred_gold_rf = rf_gold_best.predict(X_test)
y_pred_total_rf = rf_gold_best.predict(X_test)

# Evaluation
mae_gold_rf = mean_absolute_error(y_test_gold, y_pred_gold_rf)
mae_total_rf = mean_absolute_error(y_test_total, y_pred_total_rf)
r2_gold_rf = r2_score(y_test_gold, y_pred_gold_rf)
r2_total_rf = r2_score(y_test_total, y_pred_total_rf)

print(f"RandomForest Gold Medal MAE: {mae_gold_rf:.2f}, R2: {r2_gold_rf:.2f}")
print(f"RandomForest Total Medal MAE: {mae_total_rf:.2f}, R2: {r2_total_rf:.2f}")

# Cross-validation for better model performance estimation
cv_scores_gold_rf = cross_val_score(rf_gold_best, X, y_gold, cv=5, scoring='neg_mean_absolute_error')
cv_scores_total_rf = cross_val_score(rf_gold_best, X, y_total, cv=5, scoring='neg_mean_absolute_error')

print(f"Mean Cross-Validation MAE for Gold (RandomForest): {-cv_scores_gold_rf.mean():.2f}")
print(f"Mean Cross-Validation MAE for Total (RandomForest): {-cv_scores_total_rf.mean():.2f}")

# Train XGBoost model
xgb_gold = XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
xgb_gold.fit(X_train_scaled, y_train_gold)

xgb_total = XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
xgb_total.fit(X_train_scaled, y_train_total)

# Predictions for XGBoost
y_pred_gold_xgb = xgb_gold.predict(X_test_scaled)
y_pred_total_xgb = xgb_total.predict(X_test_scaled)

# Evaluation for XGBoost
mae_gold_xgb = mean_absolute_error(y_test_gold, y_pred_gold_xgb)
mae_total_xgb = mean_absolute_error(y_test_total, y_pred_total_xgb)
r2_gold_xgb = r2_score(y_test_gold, y_pred_gold_xgb)
r2_total_xgb = r2_score(y_test_total, y_pred_total_xgb)

print(f"XGBoost Gold Medal MAE: {mae_gold_xgb:.2f}, R2: {r2_gold_xgb:.2f}")
print(f"XGBoost Total Medal MAE: {mae_total_xgb:.2f}, R2: {r2_total_xgb:.2f}")

# Plot Results for RandomForest
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(y_test_gold, y_pred_gold_rf, color='blue', alpha=0.6)
plt.plot([0, max(y_test_gold)], [0, max(y_test_gold)], color='red', linestyle='--')
plt.title('RandomForest Gold Medal Prediction')

plt.subplot(1, 2, 2)
plt.scatter(y_test_total, y_pred_total_rf, color='green', alpha=0.6)
plt.plot([0, max(y_test_total)], [0, max(y_test_total)], color='red', linestyle='--')
plt.title('RandomForest Total Medal Prediction')

plt.tight_layout()
plt.show()

# Visualize XGBoost predictions
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(y_test_gold, y_pred_gold_xgb, color='blue', alpha=0.6)
plt.plot([0, max(y_test_gold)], [0, max(y_test_gold)], color='red', linestyle='--')
plt.title('XGBoost Gold Medal Prediction')

plt.subplot(1, 2, 2)
plt.scatter(y_test_total, y_pred_total_xgb, color='green', alpha=0.6)
plt.plot([0, max(y_test_total)], [0, max(y_test_total)], color='red', linestyle='--')
plt.title('XGBoost Total Medal Prediction')

plt.tight_layout()
plt.show()

# Train Linear Regression for comparison
lr_gold = LinearRegression()
lr_gold.fit(X_train_scaled, y_train_gold)

lr_total = LinearRegression()
lr_total.fit(X_train_scaled, y_train_total)

# Predictions and Evaluation for Linear Regression
y_pred_gold_lr = lr_gold.predict(X_test_scaled)
y_pred_total_lr = lr_total.predict(X_test_scaled)

mae_gold_lr = mean_absolute_error(y_test_gold, y_pred_gold_lr)
mae_total_lr = mean_absolute_error(y_test_total, y_pred_total_lr)
r2_gold_lr = r2_score(y_test_gold, y_pred_gold_lr)
r2_total_lr = r2_score(y_test_total, y_pred_total_lr)

print(f"Linear Regression Gold Medal MAE: {mae_gold_lr:.2f}, R2: {r2_gold_lr:.2f}")
print(f"Linear Regression Total Medal MAE: {mae_total_lr:.2f}, R2: {r2_total_lr:.2f}")

# Visualize Linear Regression predictions
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(y_test_gold, y_pred_gold_lr, color='blue', alpha=0.6)
plt.plot([0, max(y_test_gold)], [0, max(y_test_gold)], color='red', linestyle='--')
plt.title('Linear Regression Gold Medal Prediction')

plt.subplot(1, 2, 2)
plt.scatter(y_test_total, y_pred_total_lr, color='green', alpha=0.6)
plt.plot([0, max(y_test_total)], [0, max(y_test_total)], color='red', linestyle='--')
plt.title('Linear Regression Total Medal Prediction')

plt.tight_layout()
plt.show()
