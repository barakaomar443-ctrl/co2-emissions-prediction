# 🌍 CO2 Emissions Prediction — Climate Action through Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![SDG](https://img.shields.io/badge/UN%20SDG-13%20Climate%20Action-2E7D32)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A complete, leakage-free machine learning pipeline that predicts a country's annual **CO2 emissions** from independent socio-economic and energy indicators — built to support **UN SDG 13: Climate Action**.

> 📄 Full methodology, statistics, and results: [`reports/CO2_Emissions_Project_Report.pdf`](reports/CO2_Emissions_Project_Report.pdf)

---

## 🎯 Overview

Reliable, data-driven tools for understanding what drives national carbon emissions are essential for evidence-based climate policy. This project applies the full data science workflow — cleaning, statistical inference, predictive modeling, and deployment — to the [Our World in Data CO2 & Greenhouse Gas Emissions dataset](https://github.com/owid/co2-data).

**SDG Alignment**
| Goal | How this project contributes |
|---|---|
| 🌡️ **SDG 13 — Climate Action** | Core prediction tool for estimating & understanding national emissions drivers |
| ⚡ **SDG 7 — Affordable & Clean Energy** | Uses energy consumption as a leading predictor of emissions |
| 🏭 **SDG 9 — Industry & Infrastructure** | Links economic output (GDP) to environmental impact |

---

## 📊 Key Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 32.02 | 91.04 | 0.9900 |
| **KNN Regressor (tuned)** ⭐ | **7.79** | **37.24** | **0.9983** |

*Final model: **KNN Regressor** (GridSearchCV-tuned, k=3, distance-weighted) — selected for lowest test-set RMSE.*

<p align="center">
  <img src="figures/07_model_comparison.png" width="500"/>
</p>

**Statistical highlights** (see full report for details):
- Countries above median GDP-per-capita emit **~7.2x more CO2 per capita** than those below (Welch's t-test, p < 0.0001)
- Primary energy consumption alone explains **97.5%** of emissions variance (simple linear regression)
- 95% CI for global mean CO2 per capita: **[4.71, 5.09] tonnes**

---

## 🗂️ Repository Structure

```
├── data/
│   ├── raw/owid-co2-data-RAW.csv        # Original OWID dataset (50,411 rows, 79 cols)
│   └── processed/clean_co2_data.csv     # Cleaned, leakage-free dataset (4,592 rows)
├── src/
│   ├── 01_data_cleaning.py              # Missing values, outliers, feature engineering
│   ├── 02_eda.py                        # 6 exploratory visualizations
│   ├── 03_statistics.py                 # Hypothesis testing, CI, bootstrap
│   └── 04_ml_models.py                  # Linear Regression + KNN, tuning, evaluation
├── figures/                             # All generated charts (PNG)
├── models/
│   ├── model.pkl                        # Final trained pipeline (scaler + KNN)
│   └── feature_names.pkl                # Feature order used at training time
├── app/
│   ├── app.py                           # Streamlit prediction UI
│   └── requirements.txt
├── reports/
│   └── CO2_Emissions_Project_Report.pdf # Full 11-page written report
└── requirements.txt
```

---

## ⚙️ Dataset

| | |
|---|---|
| **Source** | [Our World in Data — CO2 and Greenhouse Gas Emissions](https://github.com/owid/co2-data) |
| **Raw size** | 50,411 rows × 79 columns (1750–2024) |
| **Cleaned size** | 4,592 rows × 16 columns (164 countries, 1995–2022) |
| **Target** | `co2` — annual CO2 emissions (million tonnes) |
| **Features** | population, gdp, energy_per_capita, primary_energy_consumption, methane, nitrous_oxide, gdp_per_capita*, energy_intensity* (*engineered) |

⚠️ **Data leakage note:** raw columns like `coal_co2`, `oil_co2`, `gas_co2`, `cement_co2` are components that sum to the target by definition. They were deliberately excluded from the feature set — including them produced an artificial R² of 1.000.

---

## 🚀 Quick Start

### 1. Clone and install
```bash
git clone https://github.com/<your-username>/co2-emissions-prediction.git
cd co2-emissions-prediction
pip install -r requirements.txt
```

### 2. Reproduce the pipeline
```bash
python src/01_data_cleaning.py
python src/02_eda.py
python src/03_statistics.py
python src/04_ml_models.py
```

### 3. Run the Streamlit app
```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501`, enter a country's indicators in the sidebar, and click **Predict**.

<p align="center">
  <img src="figures/08_prediction_interval.png" width="600"/>
</p>

---

## 🧪 Methodology

1. **Data Cleaning** — dropped rows missing target/core features, median-imputed remaining gaps, kept legitimate high-emitter outliers (China, USA, India, etc.)
2. **EDA** — 6 visualizations (distribution, boxplots, scatter, correlation heatmap, top emitters, time trend)
3. **Statistical Inference** — Welch's t-test, 95% confidence intervals, bootstrap resampling (5,000 iterations), simple linear regression interpretation
4. **Modeling** — Linear Regression baseline + KNN Regressor tuned via 5-fold `GridSearchCV`
5. **Evaluation** — MAE, MSE, RMSE, R² on held-out test set (80/20 split)
6. **Uncertainty Quantification** — 300-iteration bootstrap ensemble for 95% prediction intervals
7. **Deployment** — model serialized with `joblib`, wrapped in a Streamlit UI, deployment-ready for Streamlit Community Cloud

---

## 🛠️ Tech Stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `scipy` · `matplotlib` · `seaborn` · `Streamlit` · `joblib`

---

## 👤 Author

**Omar Baraka** — Data Analyst, [Information Technology Institute (ITI)](https://iti.gov.eg/), Data Science Track

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
The dataset is provided by [Our World in Data](https://ourworldindata.org/) under their respective license.
