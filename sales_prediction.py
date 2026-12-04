"""
CodeAlpha Data Science Internship - Task 4
Sales Prediction using Python

Predicts product sales (thousands of units) from advertising spend on TV,
Radio and Newspaper (thousands of dollars), then uses the model to analyse how
changes in advertising affect sales and how a budget could be split.

Run:  python sales_prediction.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.model_selection import (RepeatedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
CHANNELS = ["TV", "Radio", "Newspaper"]
sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------------
# 1. Load and clean
# ----------------------------------------------------------------------------
def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "advertising.csv")
    print("=" * 70)
    print("DATA OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    print("\n" + df.describe().round(2).to_string())

    # Outlier check (IQR rule) - reported, not removed (real observations)
    print("\nOutliers by IQR rule:")
    for col in df.columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        print(f"  {col:<10} {n}")
    return df


# ----------------------------------------------------------------------------
# 2. Exploratory data analysis
# ----------------------------------------------------------------------------
def explore(df: pd.DataFrame) -> None:
    corr = df.corr()
    print("\nCorrelation with Sales:\n",
          corr["Sales"].drop("Sales").round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, ch, color in zip(axes, CHANNELS, ["#1f77b4", "#2ca02c", "#d62728"]):
        sns.regplot(data=df, x=ch, y="Sales", ax=ax, color=color,
                    scatter_kws={"alpha": 0.6, "s": 25})
        ax.set_title(f"{ch} vs Sales (r = {corr.loc[ch, 'Sales']:.2f})")
        ax.set_xlabel(f"{ch} spend ($ thousands)")
    axes[0].set_ylabel("Sales (thousand units)")
    plt.tight_layout()
    plt.savefig(ROOT / "01_channel_vs_sales.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(ROOT / "02_correlation_heatmap.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, col in zip(axes, df.columns):
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(ROOT / "03_distributions.png", dpi=150)
    plt.close()

    # Does Radio's effect depend on TV spend? (synergy check)
    tmp = df.copy()
    tmp["TV level"] = pd.qcut(tmp["TV"], 3, labels=["Low TV", "Mid TV",
                                                    "High TV"])
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=tmp, x="Radio", y="Sales", hue="TV level",
                    palette="viridis", s=45)
    for lvl, g in tmp.groupby("TV level", observed=True):
        m, b = np.polyfit(g["Radio"], g["Sales"], 1)
        xs = np.linspace(0, tmp["Radio"].max(), 20)
        plt.plot(xs, m * xs + b, lw=1.2, alpha=0.7)
    plt.title("Radio vs Sales at different TV spend levels\n"
              "(steeper lines at high TV = TV and Radio work together)")
    plt.tight_layout()
    plt.savefig(ROOT / "04_tv_radio_synergy.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# 3. Modelling
# ----------------------------------------------------------------------------
def build_models() -> dict:
    return {
        "Baseline (mean)": DummyRegressor(),
        "Linear (TV+Radio+Newspaper)": LinearRegression(),
        "Linear (TV+Radio only)": None,  # filled in main() (drops Newspaper)
        "Linear + interactions": Pipeline([
            ("poly", PolynomialFeatures(2, interaction_only=True,
                                        include_bias=False)),
            ("scale", StandardScaler()),
            ("reg", LinearRegression())]),
        "Polynomial deg 2 + Ridge": Pipeline([
            ("poly", PolynomialFeatures(2, include_bias=False)),
            ("scale", StandardScaler()),
            ("reg", Ridge(alpha=1.0))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=2,
            subsample=0.8, random_state=RANDOM_STATE),
    }


def metrics(y, pred) -> dict:
    return {"R2": r2_score(y, pred),
            "MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred))}


def main() -> None:
    df = load_and_clean()
    explore(df)

    X, y = df[CHANNELS], df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"\nTrain: {len(X_train)} rows | Test: {len(X_test)} rows")

    # ---- Model comparison with repeated 5-fold CV on the training set ----
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    models = build_models()
    # TV+Radio only model: a pipeline that selects the two columns
    models["Linear (TV+Radio only)"] = Pipeline([
        ("select", ColumnTransformer([("keep", "passthrough",
                                       ["TV", "Radio"])])),
        ("reg", LinearRegression())])

    print("\n" + "=" * 70)
    print("MODEL COMPARISON - repeated 5-fold CV on training data")
    print("=" * 70)
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv,
                                 scoring="r2")
        rows.append({"Model": name, "CV_R2_mean": scores.mean(),
                     "CV_R2_std": scores.std()})
        print(f"{name:<30} R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    # ---- Test-set evaluation ----
    fitted = {n: m.fit(X_train, y_train) for n, m in models.items()}
    res = pd.DataFrame(rows)
    tm = {n: metrics(y_test, m.predict(X_test)) for n, m in fitted.items()}
    for k in ["R2", "MAE", "RMSE"]:
        res[f"Test_{k}"] = res["Model"].map({n: v[k] for n, v in tm.items()})
    res = res.sort_values("CV_R2_mean", ascending=False)
    print("\n" + "=" * 70)
    print("TEST SET RESULTS (unseen data; Sales in thousand units)")
    print("=" * 70)
    print(res.round(4).to_string(index=False))
    res.round(4).to_csv(ROOT / "model_comparison.csv", index=False)

    # Best model chosen by cross-validation only (never by the test set)
    best_name = res.iloc[0]["Model"]
    best = fitted[best_name]
    b = tm[best_name]
    print(f"\nBest model (by CV): {best_name}")
    print(f"  Test R2 = {b['R2']:.4f} | MAE = {b['MAE']:.3f} | "
          f"RMSE = {b['RMSE']:.3f}  (thousand units)")

    plot_res = res[res["Model"] != "Baseline (mean)"]
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=plot_res, x="CV_R2_mean", y="Model", hue="Model",
                palette="viridis", legend=False)
    plt.xlim(0.8, 1.0)
    plt.xlabel("Mean cross-validated R2")
    plt.title("Model Comparison")
    plt.tight_layout()
    plt.savefig(ROOT / "05_model_comparison.png", dpi=150)
    plt.close()

    pred = best.predict(X_test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(y_test, pred, alpha=0.8)
    lim = [y.min() - 1, y.max() + 1]
    axes[0].plot(lim, lim, "r--")
    axes[0].set(xlabel="Actual sales", ylabel="Predicted sales",
                title=f"Actual vs Predicted - {best_name}")
    sns.histplot(y_test - pred, bins=15, kde=True, ax=axes[1], color="coral")
    axes[1].axvline(0, color="k", ls="--")
    axes[1].set(xlabel="Residual (actual - predicted)",
                title="Residual Distribution")
    plt.tight_layout()
    plt.savefig(ROOT / "06_actual_vs_predicted.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # 4. How does advertising impact sales?
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("ADVERTISING IMPACT ANALYSIS")
    print("=" * 70)

    # (a) Plain linear coefficients with bootstrap 95% confidence intervals
    rng = np.random.default_rng(RANDOM_STATE)
    boot = []
    full = df.reset_index(drop=True)
    for _ in range(2000):
        s = full.sample(len(full), replace=True,
                        random_state=int(rng.integers(1e9)))
        boot.append(LinearRegression().fit(s[CHANNELS], s["Sales"]).coef_)
    boot = np.array(boot)
    lin = LinearRegression().fit(X, y)
    coef = pd.DataFrame({
        "Channel": CHANNELS,
        "Sales_per_$1k": lin.coef_,
        "CI_low": np.percentile(boot, 2.5, axis=0),
        "CI_high": np.percentile(boot, 97.5, axis=0)})
    coef["Significant"] = (coef.CI_low > 0) | (coef.CI_high < 0)
    print("\nLinear model: extra sales (thousand units) per extra $1k spend")
    print("(bootstrap 95% confidence intervals)")
    print(coef.round(4).to_string(index=False))
    coef.round(4).to_csv(ROOT / "channel_impact.csv", index=False)

    plt.figure(figsize=(6.5, 3.8))
    yerr = [coef["Sales_per_$1k"] - coef.CI_low,
            coef.CI_high - coef["Sales_per_$1k"]]
    plt.bar(coef.Channel, coef["Sales_per_$1k"], yerr=yerr, capsize=6,
            color=["#1f77b4", "#2ca02c", "#d62728"])
    plt.axhline(0, color="k", lw=0.8)
    plt.ylabel("Extra sales per extra $1k (thousand units)")
    plt.title("Impact of Each Channel (95% bootstrap CI)")
    plt.tight_layout()
    plt.savefig(ROOT / "07_channel_impact.png", dpi=150)
    plt.close()

    # (b) What-if: +10 ($ thousands) on one channel, from average spend
    base = pd.DataFrame([X.mean()], columns=CHANNELS)
    base_pred = best.predict(base)[0]
    print(f"\nPredicted sales at average spend {X.mean().round(1).to_dict()}: "
          f"{base_pred:.2f}")
    print("Effect of adding $10k to ONE channel (others at average):")
    whatif = []
    for ch in CHANNELS:
        alt = base.copy()
        alt[ch] += 10
        d = best.predict(alt)[0] - base_pred
        whatif.append({"Channel": ch, "Extra_sales_for_10k": d})
        print(f"  +$10k {ch:<10} -> {d:+.3f} thousand units")
    pd.DataFrame(whatif).round(4).to_csv(ROOT / "whatif_10k.csv",
                                         index=False)

    # (c) Budget allocation: same total budget, search the best split
    total = float(X.sum(axis=1).mean())
    best_alloc, best_sales = None, -np.inf
    grid = []
    lo, hi = X.min(), X.max()
    for tv in np.linspace(lo.TV, hi.TV, 60):
        for radio in np.linspace(lo.Radio, hi.Radio, 40):
            news = total - tv - radio
            if news < lo.Newspaper or news > hi.Newspaper:
                continue
            grid.append([tv, radio, news])
    grid = pd.DataFrame(grid, columns=CHANNELS)
    grid["pred"] = best.predict(grid[CHANNELS])
    top = grid.loc[grid["pred"].idxmax()]
    avg_split = pd.DataFrame([X.mean() / X.mean().sum() * total],
                             columns=CHANNELS)
    avg_pred = best.predict(avg_split)[0]
    print(f"\nBudget allocation (total fixed at ${total:.0f}k, "
          "only combinations within the observed data range):")
    print(f"  Average historical split : {avg_split.iloc[0].round(0).to_dict()}"
          f" -> {avg_pred:.2f}")
    print(f"  Best split found         : "
          f"{top[CHANNELS].round(0).to_dict()} -> {top['pred']:.2f}")
    print(f"  Predicted gain           : {top['pred'] - avg_pred:+.2f} "
          "thousand units")
    pd.DataFrame([
        {"Scenario": "Average split", **avg_split.iloc[0].round(1).to_dict(),
         "Predicted_sales": round(avg_pred, 2)},
        {"Scenario": "Best split found", **top[CHANNELS].round(1).to_dict(),
         "Predicted_sales": round(float(top["pred"]), 2)},
    ]).to_csv(ROOT / "budget_allocation.csv", index=False)

    # Response surface plot: TV x Radio at newspaper = average
    tv_g = np.linspace(lo.TV, hi.TV, 50)
    ra_g = np.linspace(lo.Radio, hi.Radio, 50)
    TT, RR = np.meshgrid(tv_g, ra_g)
    surf = pd.DataFrame({"TV": TT.ravel(), "Radio": RR.ravel(),
                         "Newspaper": X["Newspaper"].mean()})
    Z = best.predict(surf).reshape(TT.shape)
    plt.figure(figsize=(7, 5.5))
    cs = plt.contourf(TT, RR, Z, levels=15, cmap="viridis")
    plt.colorbar(cs, label="Predicted sales (thousand units)")
    plt.scatter(df["TV"], df["Radio"], c="white", s=10, alpha=0.6,
                edgecolor="k", linewidth=0.3)
    plt.xlabel("TV spend ($ thousands)")
    plt.ylabel("Radio spend ($ thousands)")
    plt.title("Predicted Sales: TV x Radio (Newspaper at average)")
    plt.tight_layout()
    plt.savefig(ROOT / "08_sales_response_surface.png", dpi=150)
    plt.close()

    joblib.dump(best, ROOT / "sales_model.joblib")
    print(f"\nSaved model -> {ROOT / 'sales_model.joblib'}")


if __name__ == "__main__":
    main()
