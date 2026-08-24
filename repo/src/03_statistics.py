"""
Statistical Analysis: Hypothesis Testing, Confidence Intervals, Bootstrap
"""
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv('data/clean_co2_data.csv')
df['co2_per_capita'] = df['co2'] * 1e6 / df['population']

results = {}

# ============================================================
# Q1: Hypothesis Test - Do high-GDP-per-capita countries have
# significantly higher CO2 per capita than low-GDP countries?
# ============================================================
median_gdp_pc = df['gdp_per_capita'].median()
high_gdp = df[df['gdp_per_capita'] > median_gdp_pc]['co2_per_capita'].dropna()
low_gdp  = df[df['gdp_per_capita'] <= median_gdp_pc]['co2_per_capita'].dropna()

t_stat, p_val = stats.ttest_ind(high_gdp, low_gdp, equal_var=False)
results['hypothesis_test'] = {
    'H0': 'Mean CO2 per capita is equal between high-income and low-income countries',
    'H1': 'Mean CO2 per capita differs between high-income and low-income countries',
    'high_gdp_mean': high_gdp.mean(),
    'low_gdp_mean': low_gdp.mean(),
    't_statistic': t_stat,
    'p_value': p_val,
    'alpha': 0.05,
    'conclusion': 'Reject H0' if p_val < 0.05 else 'Fail to reject H0'
}

# ============================================================
# Q2: Confidence Interval for mean CO2 per capita (95%)
# ============================================================
data = df['co2_per_capita'].dropna()
mean = data.mean()
sem = stats.sem(data)
ci = stats.t.interval(0.95, len(data)-1, loc=mean, scale=sem)
results['confidence_interval'] = {'mean': mean, 'sem': sem, 'ci_95': ci}

# ============================================================
# Q3: Bootstrap resampling for median CO2 emissions
# ============================================================
np.random.seed(42)
boot_medians = []
co2_data = df['co2'].dropna().values
for _ in range(5000):
    sample = np.random.choice(co2_data, size=len(co2_data), replace=True)
    boot_medians.append(np.median(sample))
boot_medians = np.array(boot_medians)
boot_ci = np.percentile(boot_medians, [2.5, 97.5])
results['bootstrap'] = {
    'original_median': np.median(co2_data),
    'bootstrap_mean_of_medians': boot_medians.mean(),
    'bootstrap_std_error': boot_medians.std(),
    'bootstrap_ci_95': tuple(boot_ci)
}

# ============================================================
# Q4: Simple linear regression coefficient interpretation
# (energy consumption -> co2), with standard error, p-value
# ============================================================
from scipy.stats import linregress
x = df['primary_energy_consumption'].values
y = df['co2'].values
slope, intercept, r_value, p_value, std_err = linregress(x, y)
results['simple_regression'] = {
    'slope': slope, 'intercept': intercept, 'r_squared': r_value**2,
    'p_value': p_value, 'std_err': std_err,
    'interpretation': f'Each additional unit of primary energy consumption is associated with {slope:.4f} million tonnes increase in CO2 emissions'
}

# Print all results
for k, v in results.items():
    print(f"\n=== {k.upper()} ===")
    for kk, vv in v.items():
        print(f"  {kk}: {vv}")

import json
with open('report/statistical_results.json', 'w') as f:
    json.dump({k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in results.items()}, f, indent=2, default=str)
print("\nSaved to report/statistical_results.json")
