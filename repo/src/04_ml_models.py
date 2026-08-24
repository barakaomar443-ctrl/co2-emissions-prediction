"""
Machine Learning: Train/Test Split, Linear Regression, KNN Regressor,
Hyperparameter Tuning, Evaluation, Prediction Intervals via Bootstrap
"""
import pandas as pd
import numpy as np
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv('data/clean_co2_data.csv')

# NOTE: coal_co2, oil_co2, gas_co2, cement_co2 are DIRECT COMPONENTS that sum up to
# the target 'co2' by definition (co2 ~ coal+oil+gas+cement+flaring). Including them
# would be data leakage (the model would just be adding numbers, R2 = 1.0 artificially).
# We exclude them and keep only genuinely independent socio-economic/energy predictors.
features = ['population','gdp','energy_per_capita','primary_energy_consumption',
            'methane','nitrous_oxide','gdp_per_capita','energy_intensity']
target = 'co2'

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train shape:", X_train.shape, " Test shape:", X_test.shape)

# ---------------- Model 1: Linear Regression ----------------
lr_pipe = Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())])
lr_pipe.fit(X_train, y_train)
pred_lr = lr_pipe.predict(X_test)

# ---------------- Model 2: KNN Regressor with GridSearchCV ----------------
knn_pipe = Pipeline([('scaler', StandardScaler()), ('model', KNeighborsRegressor())])
param_grid = {'model__n_neighbors': [3,5,7,9,11,13,15], 'model__weights': ['uniform','distance']}
grid = GridSearchCV(knn_pipe, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train)
knn_best = grid.best_estimator_
pred_knn = knn_best.predict(X_test)
print("\nBest KNN params:", grid.best_params_)

# ---------------- Evaluation ----------------
def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"\n{name}: MAE={mae:.3f} | MSE={mse:.3f} | RMSE={rmse:.3f} | R2={r2:.4f}")
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2}

eval_results = {}
eval_results['Linear Regression'] = evaluate(y_test, pred_lr, 'Linear Regression')
eval_results['KNN Regressor'] = evaluate(y_test, pred_knn, f'KNN Regressor (best k={grid.best_params_["model__n_neighbors"]})')

best_model_name = min(eval_results, key=lambda k: eval_results[k]['RMSE'])
best_model = lr_pipe if best_model_name == 'Linear Regression' else knn_best
print(f"\n>>> Selected final model: {best_model_name}")

# ---------------- Prediction Interval via Bootstrap ----------------
np.random.seed(42)
n_boot = 300
boot_preds = np.zeros((n_boot, len(X_test)))
X_train_arr = X_train.reset_index(drop=True)
y_train_arr = y_train.reset_index(drop=True)

for i in range(n_boot):
    idx = np.random.choice(len(X_train_arr), len(X_train_arr), replace=True)
    Xb, yb = X_train_arr.iloc[idx], y_train_arr.iloc[idx]
    if best_model_name == 'Linear Regression':
        m = Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())])
    else:
        m = Pipeline([('scaler', StandardScaler()), ('model', KNeighborsRegressor(**{k.replace('model__',''):v for k,v in grid.best_params_.items()}))])
    m.fit(Xb, yb)
    boot_preds[i] = m.predict(X_test)

lower_bound = np.percentile(boot_preds, 2.5, axis=0)
upper_bound = np.percentile(boot_preds, 97.5, axis=0)
point_pred = best_model.predict(X_test)

coverage = np.mean((y_test.values >= lower_bound) & (y_test.values <= upper_bound))
print(f"\n95% Prediction Interval empirical coverage on test set: {coverage*100:.1f}%")

# Sample of predictions with intervals
sample_df = pd.DataFrame({
    'Actual': y_test.values[:10],
    'Predicted': point_pred[:10],
    'Lower_95': lower_bound[:10],
    'Upper_95': upper_bound[:10]
})
print("\nSample predictions with 95% intervals:")
print(sample_df.round(2))

# ---------------- Model comparison plot ----------------
plt.figure(figsize=(7,6))
plt.scatter(y_test, pred_lr, alpha=0.4, label='Linear Regression', color='#2E86AB')
plt.scatter(y_test, pred_knn, alpha=0.4, label='KNN Regressor', color='#A23B72')
lims = [0, max(y_test.max(), pred_lr.max(), pred_knn.max())]
plt.plot(lims, lims, 'k--', alpha=0.5, label='Perfect Prediction')
plt.xlabel('Actual CO2 Emissions')
plt.ylabel('Predicted CO2 Emissions')
plt.title('Model Predictions vs Actual Values')
plt.legend()
plt.tight_layout()
plt.savefig('figures/07_model_comparison.png', dpi=150)
plt.close()

# Prediction interval plot for a subset
plt.figure(figsize=(10,5))
idx_sort = np.argsort(y_test.values)[:40]
plt.plot(range(len(idx_sort)), y_test.values[idx_sort], 'o', color='black', label='Actual', markersize=4)
plt.plot(range(len(idx_sort)), point_pred[idx_sort], color='#C73E1D', label='Predicted')
plt.fill_between(range(len(idx_sort)), lower_bound[idx_sort], upper_bound[idx_sort], alpha=0.3, color='#C73E1D', label='95% Prediction Interval')
plt.legend()
plt.title('Predictions with 95% Bootstrap Prediction Intervals (sample)')
plt.xlabel('Test sample (sorted)')
plt.ylabel('CO2 Emissions')
plt.tight_layout()
plt.savefig('figures/08_prediction_interval.png', dpi=150)
plt.close()

# ---------------- Save model & artifacts (Bonus 1) ----------------
joblib.dump(best_model, 'models/model.pkl')
joblib.dump(features, 'models/feature_names.pkl')

with open('report/ml_results.json', 'w') as f:
    json.dump({
        'features': features,
        'target': target,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'evaluation': eval_results,
        'best_model': best_model_name,
        'best_knn_params': grid.best_params_,
        'prediction_interval_coverage': coverage,
    }, f, indent=2, default=str)

print("\nModel saved to models/model.pkl")
print("All ML artifacts saved.")
