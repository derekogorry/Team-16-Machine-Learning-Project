# STEP 6: EVALUATION, FEATURE IMPORTANCE & KAGGLE GENERALIZATION TEST

#Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.metrics import mean_absolute_error
# scipy.stats: for Spearman rank correlation 
from scipy import stats

# LOADS EVERYTHING WE NEED
data    = joblib.load("train_test_data.pkl")
X_test  = data["X_test"]
y_test  = data["y_test"]
numeric_cols     = data["numeric_cols"]
categorical_cols = data["categorical_cols"]

# Feature names in the order the preprocessor outputs them (numeric first, then categorical)
feature_names = numeric_cols + categorical_cols

# Load the three trained models
lr  = joblib.load("model_lr.pkl") #Linear regression
gbr = joblib.load("model_gbr.pkl") #Gradient boosting
nn  = joblib.load("model_nn.pkl") #Neural etworks

print("Models and data loaded successfully.")

# HELPER: compute MAE in dollars
def get_mae_dollars(model, X, y_log):
    """Predict with model, reverse log transform, return MAE in dollars."""
    preds_log = model.predict(X)
    return mean_absolute_error(np.expm1(y_log), np.expm1(preds_log))

# Compute MAE for each model
model_names = ["Linear Regression", "Gradient Boosting", "Neural Network"]
models      = [lr, gbr, nn]
maes        = [get_mae_dollars(m, X_test, y_test) for m in models]

print("\nTest Set MAE (dollars):")
for name, mae in zip(model_names, maes):
    print(f"  {name:<25} ${mae:,.0f}")


# CHART 1: MAE BAR CHART — MODEL COMPARISON
print("\nGenerating chart 1: model comparison...")

fig, ax = plt.subplots(figsize=(9, 5))

# Colors chosen to match the project's three model categories
colors = ["#7F77DD", "#1D9E75", "#378ADD"]

bars = ax.bar(model_names, maes, color=colors, width=0.5, edgecolor="white")

# Add the dollar amount for easy readability
for bar, mae in zip(bars, maes):
    ax.text(
        bar.get_x() + bar.get_width() / 2,   # x center of bar
        bar.get_height() + 200,                # just above the bar top
        f"${mae:,.0f}",
        ha="center", va="bottom", fontsize=11, fontweight="bold"
    )

ax.set_ylabel("Mean Absolute Error (USD)")
ax.set_title("Model comparison — MAE on Ames test set\n(lower = more accurate predictions)")
ax.set_ylim(0, max(maes) * 1.18)   # add headroom above tallest bar for labels
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))  # format y-axis as dollars
plt.tight_layout()
plt.savefig("eval_model_comparison.png", dpi=120)
plt.show()
print("Saved: eval_model_comparison.png")


# CHART 2: PREDICTED VS ACTUAL
# Points above the line = model overestimated; below = underestimated;
# The tighter the cloud around the line, the better our model is.

print("\nGenerating chart 2: predicted vs actual...")

# Find the best model (lowest MAE)
best_idx   = maes.index(min(maes))
best_model = models[best_idx]
best_name  = model_names[best_idx]

# Get predictions in real dollar scale
actual    = np.expm1(y_test)
predicted = np.expm1(best_model.predict(X_test))

fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(actual, predicted, alpha=0.3, s=12, color="#1D9E75", label="Houses")

# Draw the "perfect prediction" diagonal line
max_val = max(actual.max(), predicted.max())
ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect prediction")

ax.set_xlabel("Actual SalePrice ($)")
ax.set_ylabel("Predicted SalePrice ($)")
ax.set_title(f"{best_name} — Predicted vs Actual\n(points closer to the red line = better)")
ax.legend()

# Format axes as dollars
fmt = plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
ax.xaxis.set_major_formatter(fmt)
ax.yaxis.set_major_formatter(fmt)

plt.tight_layout()
plt.savefig("eval_predicted_vs_actual.png", dpi=120)
plt.show()
print("Saved: eval_predicted_vs_actual.png")


# CHART 3: FEATURE IMPORTANCE (Gradient Boosting only)
# Gradient Boosting records how much each feature reduced prediction error across all 300 trees;
# To tell us what house characteristics matter most for predicting price.
print("\nGenerating chart 3: feature importance...")

importances = gbr.feature_importances_   # array of importance scores, one per feature

# Sort features from most to least important, take the top 20
indices_sorted = np.argsort(importances)[::-1][:20]  # [::-1] reverses to descending

top_feature_names = [feature_names[i] if i < len(feature_names) else f"feature_{i}"
                     for i in indices_sorted]
top_importances   = importances[indices_sorted]

fig, ax = plt.subplots(figsize=(10, 7))

# Horizontal bar chart — easier to read long feature names
ax.barh(
    top_feature_names[::-1],   # reverse so most important is at the TOP
    top_importances[::-1],
    color="#1D9E75",
    edgecolor="white"
)

ax.set_xlabel("Relative feature importance")
ax.set_title("Top 20 most important features — Gradient Boosting\n(what the model relies on most to predict price)")
plt.tight_layout()
plt.savefig("eval_feature_importance.png", dpi=120)
plt.show()
print("Saved: eval_feature_importance.png")

# Print top 10 as text 
print("\nTop 10 most important features:")
for rank, (feat, imp) in enumerate(zip(top_feature_names[:10], top_importances[:10]), 1):
    print(f"  {rank:>2}. {feat:<30} importance = {imp:.4f}")


# KAGGLE GENERALIZATION TEST
# Independent Experiment for the case of our study:
# Can a model trained entirely on Iowa houses rank Indian houses by price?

if os.path.exists("kaggle_processed.pkl"):
    print("\n" + "=" * 60)
    print("KAGGLE GENERALIZATION TEST")
    print("=" * 60)

    kaggle_data    = joblib.load("kaggle_processed.pkl")
    kaggle_X       = kaggle_data["kaggle_X"]     # scaled Kaggle features
    kaggle_y_log   = kaggle_data["kaggle_y"]     # log(price) in rupees
    feature_map    = kaggle_data["feature_mapping"]
    # feature_map = {"area": "GrLivArea", "bedrooms": "BedroomAbvGr", ...}

    # Our Ames-trained GBR expects 80 features, but as we only have 4 from Kaggle.
    # We opt to train a simplified version of GBR using only those 4 features
    # from Ames & test on Kaggle.

    data_ames    = joblib.load("train_test_data.pkl")
    X_train_full = data_ames["X_train"]
    y_train      = data_ames["y_train"]

    # The 4 shared Ames features are in these column positions
    ames_shared_cols = list(feature_map.values())
    # [GrLivArea, BedroomAbvGr, FullBath, GarageCars]
    shared_indices = [
        numeric_cols.index(col) for col in ames_shared_cols
        if col in numeric_cols
    ]

    print(f"\nTraining a simplified GBR on only {len(shared_indices)} shared features:")
    print(f"  {[numeric_cols[i] for i in shared_indices]}")

    # Extract only the shared feature columns from the Ames training set
    X_train_shared = X_train_full[:, shared_indices]

    # Train a fresh GBR on just these 4 features
    from sklearn.ensemble import GradientBoostingRegressor
    gbr_shared = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=3, random_state=42
    )
    gbr_shared.fit(X_train_shared, y_train)

    # Now predict on Kaggle
    kaggle_preds_log = gbr_shared.predict(kaggle_X)

    # SPEARMAN RANK CORRELATION
    # Measures if model correctly orders houses cheapest -> most expensive
    # even if actual price scale is totally different (dollars vs rupees)
    spearman_corr, p_value = stats.spearmanr(kaggle_y_log, kaggle_preds_log)

    print(f"\nSpearman Rank Correlation: {spearman_corr:.3f}  (p = {p_value:.4f})")
    print("  Interpretation:")
    if spearman_corr > 0.6:
        print("  STRONG — the model correctly orders Kaggle houses by price")
        print("  This suggests it learned universal housing patterns, not just Iowa quirks")
    elif spearman_corr > 0.3:
        print("  MODERATE — partial generalization to the Kaggle dataset")
        print("  The model transfers some knowledge but misses market-specific patterns")
    else:
        print("  WEAK — the model does not generalize well to the Kaggle dataset")
        print("  Iowa-specific features likely don't transfer to this housing market")

    # Scatter plot: Kaggle actual vs predicted (in log scale — same units)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(kaggle_y_log, kaggle_preds_log, alpha=0.5, s=20, color="#D85A30")
    # Reference line for perfect predictions
    mn = min(kaggle_y_log.min(), kaggle_preds_log.min())
    mx = max(kaggle_y_log.max(), kaggle_preds_log.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect ranking")
    ax.set_xlabel("Actual log(price) — Kaggle dataset")
    ax.set_ylabel("Predicted log(price) — Ames-trained model")
    ax.set_title(
        f"Kaggle generalization test\n"
        f"Spearman ρ = {spearman_corr:.3f} — using {len(shared_indices)} shared features"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig("eval_kaggle_generalization.png", dpi=120)
    plt.show()
    print("Saved: eval_kaggle_generalization.png")

    print("\n── DISCUSSION ────────────────────────────────────────────")
    print("Why this test matters for your project report:")
    print("  The Ames and Kaggle datasets come from different countries,")
    print("  currencies, and housing markets. Merging them as raw data")
    print("  would have corrupted the model. Instead, using the Ames")
    print("  dataset for training & Kagle for a generalization test")
    print("  lets us ask: do the patterns our model learned (bigger area")
    print("  = higher price, more bathrooms = higher price) hold across")
    print("  very different real estate markets?")
    print("  The Spearman correlation above answers that question.")

else:
    print("\nKaggle processed data not found — skipping generalization test.")
    print("(Run step1_setup.py and step3_preprocessing.py with Housing.csv present)")

print("\nStep 6 complete! All charts saved.")
print("Your final report should include:")
print("  eval_model_comparison.png")
print("  eval_predicted_vs_actual.png")
print("  eval_feature_importance.png")
print("  eval_kaggle_generalization.png  (if Kaggle data was available)")