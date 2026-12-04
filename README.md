# 📈 Sales Prediction using Python

**CodeAlpha Data Science Internship — Task 4**

Predicts product **sales (thousand units)** from advertising spend on **TV, Radio and Newspaper**
(in thousands of dollars), then uses the model to show how changes in advertising affect sales and how a
fixed budget could be split between channels.

## 📌 Objectives
- Predict future sales from advertising spend
- Prepare data through cleaning, transformation and feature selection
- Use regression models to forecast sales
- Analyse how changes in advertising impact sales
- Deliver actionable insights for marketing strategy

## 📂 Project Structure
```
CodeAlpha_SalesPrediction/
├── sales_prediction.py          # Full pipeline: EDA -> models -> evaluation -> impact analysis
├── predict_sales.py             # Predict sales for a new advertising budget
├── advertising.csv              # Dataset (200 markets)
├── sales_model.joblib           # Trained model
├── model_comparison.csv         # CV and test metrics for every model
├── channel_impact.csv           # Effect of each channel with confidence intervals
├── whatif_10k.csv               # Effect of +$10k on each channel
├── budget_allocation.csv        # Budget split scenarios
├── 01_...08_*.png               # Plots
├── requirements.txt
└── README.md
```

## 📊 Dataset
The classic Advertising dataset: 200 markets, no missing values, no duplicates.

| Column | Description |
|---|---|
| `TV` | TV advertising spend ($ thousands) |
| `Radio` | Radio advertising spend ($ thousands) |
| `Newspaper` | Newspaper advertising spend ($ thousands) |
| `Sales` | **Target** — sales (thousand units) |

> The dataset has three advertising platforms but no time or customer-segment columns, so this project uses
> **regression** (not time-series forecasting) and compares spend across platforms.

## 🔬 Methodology
1. **Cleaning** — checked missing values, duplicates and outliers (2 mild Newspaper outliers, kept as real observations).
2. **EDA** — scatter plots with trend lines, correlation heatmap, distributions, and a TV × Radio synergy check.
3. **Feature selection / transformation** — compared models with and without Newspaper, with interaction terms,
   and with polynomial features (inside scikit-learn pipelines with scaling).
4. **Model comparison** — repeated 5-fold cross-validation (3 repeats) on the training set for 7 models.
5. **Final evaluation** — best model by cross-validation tested **once** on a held-out 20% test set (40 markets).
6. **Impact analysis** — bootstrap confidence intervals for channel effects, what-if scenarios and budget allocation.

## 📈 Results

| Model | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| **Polynomial (deg 2) + Ridge (selected)** | **0.979** | 0.988 | 0.485 | 0.621 |
| Gradient Boosting | 0.972 | 0.986 | 0.572 | 0.677 |
| Random Forest | 0.965 | 0.980 | 0.663 | 0.791 |
| Linear + interactions | 0.957 | 0.975 | 0.668 | 0.887 |
| Linear (TV + Radio only) | 0.882 | 0.901 | 1.444 | 1.771 |
| Linear (TV + Radio + Newspaper) | 0.880 | 0.899 | 1.461 | 1.782 |
| Baseline (mean) | −0.073 | −0.005 | 4.963 | 5.631 |

The selected model explains about **98% of the variation in sales**, with an average error of roughly
**485 units** (0.485 thousand) on unseen markets. A plain linear model reaches only ~90%.

![Model Comparison](05_model_comparison.png)
![Actual vs Predicted](06_actual_vs_predicted.png)

## 💡 Key Insights — how advertising affects sales

**1. Radio gives the most extra sales per dollar; TV is the biggest overall driver.**
In the linear model, each extra $1k brings about **+0.19** thousand units on Radio versus **+0.046** on TV
(95% intervals do not overlap). TV has the strongest raw correlation with sales (0.78) because it is where most
money is spent.

**2. Newspaper adds essentially nothing once TV and Radio are known.**
Its effect is −0.001 with a 95% interval of [−0.013, +0.012], which includes zero. Newspaper only looks
correlated with sales (0.23) because it is correlated with Radio spend (0.35).

**3. TV and Radio work better together.**
Adding an interaction term raises CV R² from 0.88 to 0.96. Radio spend is far more effective in markets that
also have high TV spend.

![TV Radio Synergy](04_tv_radio_synergy.png)
![Channel Impact](07_channel_impact.png)

**4. What-if (from average spend, +$10k on one channel):** Radio ≈ **+1.91**, TV ≈ **+0.43**,
Newspaper ≈ **+0.04** thousand units.

**5. Budget allocation (total fixed at about $201k).** Within the range of spend seen in the data, the model's
best split puts roughly **$151k TV / $48k Radio / ~$1k Newspaper**, predicting about **19.5 vs 14.6** thousand units
for the historical average split.

### 🎯 Business recommendations
- Move money out of **Newspaper** and into **Radio** and **TV**.
- Do not treat TV and Radio as alternatives; run them together.
- Test any large budget shift gradually before committing, because of the caveats below.

### ⚠️ Limitations
- The data is **observational**, so results show association, not proven cause and effect. The +4.9 gain from
  re-allocating budget is a model estimate at the edge of the observed data and should be treated as optimistic.
- Radio effects are only reliable up to ~$50k spend (the maximum in the data); returns at higher spend are unknown.
- Only 200 markets; the 40-sample test set is small, so cross-validation scores are the more reliable guide.
- No time or customer-segment information, so this is not a time-series forecast.

## 🚀 How to Run
```bash
git clone https://github.com/unknownjoel101-stack/CodeAlpha_SalesPrediction.git
cd CodeAlpha_SalesPrediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python sales_prediction.py              # train, evaluate, analyse, save plots + model
python predict_sales.py 150 30 20       # predict sales for TV=150, Radio=30, Newspaper=20
```
Example output: `Predicted sales: 15.96 thousand units (about 15,964 units)`

## 🛠 Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib

## 👤 Author
**<your name><Joel Gaiwkad>** — CodeAlpha Data Science Intern
[LinkedIn](https://linkedin.com/in/<your-profile>) · [GitHub](https://github.com/unknownjoel101-stack)

#CodeAlpha #DataScience #MachineLearning #SalesPrediction
