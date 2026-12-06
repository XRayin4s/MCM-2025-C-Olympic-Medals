"""2025 MCM C: archive audit and a new, explicitly limited forecasting baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/official'
OUTPUT = ROOT / 'outputs'
FEATURES = ['Year', 'Gold_lag1', 'Total_lag1', 'Gold_mean3', 'Total_mean3']


def load_data():
    return {p.name.removesuffix('.gz').removesuffix('.csv'): pd.read_csv(p, encoding='latin1' if p.name in
            {'summerOly_programs.csv', 'data_dictionary.csv'} else 'utf-8-sig')
            for p in [*DATA.glob('*.csv'), *[q for q in DATA.glob('*.csv.gz') if not q.with_suffix('').exists()]]}


def models(trees=200):
    return {
        'LinearRegression': make_pipeline(StandardScaler(), LinearRegression()),
        'RandomForest': RandomForestRegressor(n_estimators=trees, random_state=42, n_jobs=2),
        'XGBoost': XGBRegressor(n_estimators=trees, max_depth=3, learning_rate=0.05,
                              objective='reg:squarederror', random_state=42, n_jobs=2),
    }


def archive_comparison(medals):
    """Recreate the saved feature choice, including its errors, for diagnosis only.

    The full 243-combination RF grid search is omitted; these metrics are not
    claimed to match the paper. Gold-model reuse is deliberately shown separately.
    """
    train, test = train_test_split(medals, test_size=0.2, random_state=42)
    features = ['Year', 'Gold', 'Total']
    rows = []
    for name, model in models(100).items():
        for target in ['Gold', 'Total']:
            model.fit(train[features], train[target])
            pred = model.predict(test[features])
            rows.append(dict(model=name, target=target, MAE=mean_absolute_error(test[target], pred),
                             R2=r2_score(test[target], pred)))
    wrong = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)
    wrong.fit(train[features], train.Gold)
    pred = wrong.predict(test[features])
    rows.append(dict(model='RF_gold_reused_for_total_BUG', target='Total',
                     MAE=mean_absolute_error(test.Total, pred), R2=r2_score(test.Total, pred)))
    return pd.DataFrame(rows)


def make_panel(medals):
    # Fixed modern medal-table cohort. Absent rows are zero medal counts, NOT
    # evidence of participation. Never-medallist countries are outside this baseline.
    years = sorted(medals.loc[medals.Year >= 1992, 'Year'].unique())
    countries = sorted(medals.loc[medals.Year >= 1992, 'NOC'].unique())
    index = pd.MultiIndex.from_product([countries, years + [2028]], names=['NOC', 'Year'])
    panel = medals.set_index(['NOC', 'Year'])[['Gold', 'Total']].reindex(index).reset_index()
    history = panel.Year < 2028
    panel.loc[history, ['Gold', 'Total']] = panel.loc[history, ['Gold', 'Total']].fillna(0)
    for target in ['Gold', 'Total']:
        grouped = panel.groupby('NOC')[target]
        panel[f'{target}_lag1'] = grouped.shift(1)
        panel[f'{target}_mean3'] = grouped.transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    return panel.dropna(subset=FEATURES)


def backtest(panel, trees=200):
    rows = []
    # Rolling origin: never use a later Olympics to predict an earlier one.
    # Each fold includes only countries already present in the historical medal table.
    medals = pd.read_csv(DATA / 'summerOly_medal_counts.csv')
    for year in [2016, 2020, 2024]:
        eligible = medals.loc[(medals.Year >= 1992) & (medals.Year < year), 'NOC'].unique()
        train = panel[(panel.Year < year) & panel.NOC.isin(eligible)]
        test = panel[(panel.Year == year) & panel.NOC.isin(eligible)]
        for target in ['Gold', 'Total']:
            predictions = {'PreviousGames': test[f'{target}_lag1'].to_numpy()}
            for name, model in models(trees).items():
                model.fit(train[FEATURES], train[target])
                predictions[name] = np.maximum(0, model.predict(test[FEATURES]))
            for name, pred in predictions.items():
                rows.append(dict(year=year, target=target, model=name, samples=len(test),
                                 MAE=mean_absolute_error(test[target], pred), R2=r2_score(test[target], pred)))
    return pd.DataFrame(rows)


def forecast(panel):
    # Forecast only 2024 medallists for comparability with the archived CSV.
    medals = pd.read_csv(DATA / 'summerOly_medal_counts.csv')
    cohort = medals.loc[medals.Year == 2024, 'NOC']
    future = panel[(panel.Year == 2028) & panel.NOC.isin(cohort)].copy()
    train = panel[panel.Year <= 2024]
    for target in ['Gold', 'Total']:
        model = models()['XGBoost']
        model.fit(train[FEATURES], train[target])
        future[f'{target}_2028'] = np.maximum(0, model.predict(future[FEATURES]))
    # Enforce logical order, retaining continuous expected counts rather than rounding.
    future.Total_2028 = np.maximum(future.Total_2028, future.Gold_2028)
    return future[['NOC', 'Gold_2028', 'Total_2028']].sort_values('Total_2028', ascending=False)


def main():
    OUTPUT.mkdir(exist_ok=True)
    data = load_data()
    medals = data['summerOly_medal_counts']
    panel = make_panel(medals)
    archive_comparison(medals).to_csv(OUTPUT / 'archive_diagnostic.csv', index=False)
    scores = backtest(panel)
    scores.to_csv(OUTPUT / 'rolling_backtest.csv', index=False)
    forecast(panel).to_csv(OUTPUT / 'baseline_2028.csv', index=False)
    print(scores.groupby(['target', 'model'])[['MAE', 'R2']].mean().to_string())


if __name__ == '__main__':
    main()
