"""
CO2 Emissions Prediction Project
Step 1: Data Loading & Cleaning
"""
import pandas as pd
import numpy as np

df = pd.read_csv('data/owid-co2-data.csv')

# Keep only real countries (drop aggregates: iso_code is null for regions/income-groups)
df = df[df['iso_code'].notnull()].copy()
# also drop non-standard iso codes used for aggregates like OWID_WRL
df = df[~df['iso_code'].str.startswith('OWID')].copy()

# Focus on modern era with reasonable data availability
df = df[(df['year'] >= 1995) & (df['year'] <= 2022)].copy()

# Select relevant features for the regression task
cols = ['country','year','iso_code','co2','co2_per_capita','population','gdp',
        'energy_per_capita','primary_energy_consumption','coal_co2','oil_co2',
        'gas_co2','cement_co2','methane','nitrous_oxide','gdp']
df = df[['country','year','iso_code','population','gdp','energy_per_capita',
         'primary_energy_consumption','coal_co2','oil_co2','gas_co2','cement_co2',
         'methane','nitrous_oxide','co2']].copy()

print("Shape before cleaning:", df.shape)
print("\nMissing values per column:")
print(df.isnull().sum())

# Target variable co2 must exist
df = df.dropna(subset=['co2'])
print("\nAfter dropping missing target (co2):", df.shape)

# Drop rows with no gdp/population (core features) - can't reliably impute economic indicators
df = df.dropna(subset=['population','gdp'])
print("After dropping missing population/gdp:", df.shape)

# For remaining feature columns, fill missing with 0 (many countries genuinely have 0 coal/gas/cement/oil production-based emissions)
fill_cols = ['energy_per_capita','primary_energy_consumption','coal_co2','oil_co2',
             'gas_co2','cement_co2','methane','nitrous_oxide']
for c in fill_cols:
    df[c] = df[c].fillna(df[c].median())

print("\nMissing after cleaning:")
print(df.isnull().sum())

# Outlier detection using IQR on target
Q1, Q3 = df['co2'].quantile(0.25), df['co2'].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
outliers = df[(df['co2'] < lower) | (df['co2'] > upper)]
print(f"\nOutliers detected (IQR method) in target 'co2': {len(outliers)} rows ({len(outliers)/len(df)*100:.1f}%)")
print("These are mostly large emitters (China, USA, India, Russia) - legitimate extreme values, NOT removed.")
print("Sample outlier countries:", outliers['country'].value_counts().head(8).to_dict())

# Feature engineering
df['gdp_per_capita'] = df['gdp'] / df['population']
df['energy_intensity'] = df['primary_energy_consumption'] / df['population']

# Final dataset
df.to_csv('data/clean_co2_data.csv', index=False)
print("\nFinal cleaned dataset shape:", df.shape)
print("Countries:", df['country'].nunique(), " | Years:", df['year'].min(), "-", df['year'].max())
print(df.describe().T)
