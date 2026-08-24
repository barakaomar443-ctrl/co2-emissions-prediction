import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
df = pd.read_csv('data/clean_co2_data.csv')
df['co2_per_capita'] = df['co2'] * 1e6 / df['population']

# 1. Histogram of target (log scale insight)
fig, axes = plt.subplots(1,2, figsize=(12,4.5))
sns.histplot(df['co2'], bins=50, ax=axes[0], color='#2E86AB')
axes[0].set_title('Distribution of CO2 Emissions (raw)')
axes[0].set_xlabel('CO2 Emissions (Million Tonnes)')
sns.histplot(np.log1p(df['co2']), bins=50, ax=axes[1], color='#A23B72')
axes[1].set_title('Distribution of log(CO2 Emissions)')
axes[1].set_xlabel('log(1 + CO2)')
plt.tight_layout()
plt.savefig('figures/01_histogram_co2.png', dpi=150)
plt.close()

# 2. Boxplot - co2 per capita by decade groupings (outlier detection viz)
df['decade'] = (df['year']//10)*10
plt.figure(figsize=(10,5))
sns.boxplot(data=df, x='decade', y='co2_per_capita', color='#F18F01')
plt.title('CO2 Per Capita Distribution by Decade (Outlier Detection)')
plt.ylabel('CO2 per Capita (tonnes)')
plt.tight_layout()
plt.savefig('figures/02_boxplot_decade.png', dpi=150)
plt.close()

# 3. Scatter: gdp_per_capita vs co2_per_capita
plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x='gdp_per_capita', y='co2_per_capita', alpha=0.4, color='#3B1F2B')
plt.xscale('log')
plt.title('GDP per Capita vs CO2 per Capita')
plt.xlabel('GDP per Capita (log scale, USD)')
plt.ylabel('CO2 per Capita (tonnes)')
plt.tight_layout()
plt.savefig('figures/03_scatter_gdp_co2.png', dpi=150)
plt.close()

# 4. Bar plot: top 15 emitting countries (latest year)
latest = df[df['year']==df['year'].max()].sort_values('co2', ascending=False).head(15)
plt.figure(figsize=(10,6))
sns.barplot(data=latest, y='country', x='co2', palette='rocket')
plt.title(f'Top 15 CO2 Emitting Countries ({df["year"].max()})')
plt.xlabel('CO2 Emissions (Million Tonnes)')
plt.tight_layout()
plt.savefig('figures/04_barplot_top15.png', dpi=150)
plt.close()

# 5. Correlation heatmap
num_cols = ['population','gdp','energy_per_capita','primary_energy_consumption',
            'coal_co2','oil_co2','gas_co2','cement_co2','methane','nitrous_oxide',
            'gdp_per_capita','energy_intensity','co2']
plt.figure(figsize=(11,9))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title('Correlation Heatmap of Features')
plt.tight_layout()
plt.savefig('figures/05_heatmap_corr.png', dpi=150)
plt.close()

# 6. Trend over time - global emissions
trend = df.groupby('year')['co2'].sum().reset_index()
plt.figure(figsize=(10,5))
sns.lineplot(data=trend, x='year', y='co2', marker='o', color='#C73E1D')
plt.title('Total CO2 Emissions Trend (Sample Countries, 1995-2022)')
plt.ylabel('Total CO2 (Million Tonnes)')
plt.tight_layout()
plt.savefig('figures/06_trend_line.png', dpi=150)
plt.close()

print("EDA visualizations saved to figures/")
print("\nCorrelation with target (co2):")
print(corr['co2'].sort_values(ascending=False))
