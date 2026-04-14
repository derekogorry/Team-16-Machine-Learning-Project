# STEP 4: TRAIN ALL THREE MODELS
# MODEL 1 — Linear Regression (baseline)
# MODEL 2 — Gradient Boosting Regressor (GBR)
# MODEL 3 — Neural Network (MLPRegressor)
#
# EVALUATION METRIC: Mean Absolute Error (MAE)
#   MAE = average |predicted price − actual price|
#   In the same units as the target (dollars).

#Import Libraries
import numpy as np
import joblib

#Scikit-learn models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

#mean_absolute_error: computes our evaluation metric
from sklearn.metrics import mean_absolute_error


# LOAD THE PREPROCESSED DATA FROM STEP 3
data = joblib.load("train_test_data.pkl")

# Unpack dictionary into individual vars for convenience
X_train = data["X_train"]   # processed training features (numpy array)
X_test  = data["X_test"]    # processed test features (numpy array)
y_train = data["y_train"]   # log(SalePrice) for training houses
y_test  = data["y_test"]    # log(SalePrice) for test houses

print(f"Training set: {X_train.shape[0]} houses, {X_train.shape[1]} features")
print(f"Test set:     {X_test.shape[0]} houses, {X_test.shape[1]} features")

# helper function to compute MAE in DOLLARS (not log-dollars)
# We convert back from log scale using np.expm1(), which reverses np.log1p()
def compute_mae_dollars(model, X, y_true_log):
    """
    Predict on X, reverse the log transform, and return MAE in real dollars.
    
    Parameters:
        model      : a trained sklearn model with a .predict() method
        X          : the feature matrix to predict on
        y_true_log : the true target values in log scale
    
    Returns:
        MAE in dollars (float)
    """
    y_pred_log = model.predict(X)            # predict in log scale
    y_pred     = np.expm1(y_pred_log)        # reverse log: expm1(x) = e^x - 1
    y_true     = np.expm1(y_true_log)        # reverse log on true values too
    return mean_absolute_error(y_true, y_pred)

# Dictionary stores results to compare at the end
results = {}

# MODEL 1: LINEAR REGRESSION (BASELINE)
print("\n" + "=" * 60)
print("MODEL 1: Linear Regression")
print("=" * 60)

# Create the model object but don't train yet
lr = LinearRegression()

# .fit() has the model learn the weights
print("Training...")
lr.fit(X_train, y_train)

# Evaluate test set
lr_mae = compute_mae_dollars(lr, X_test, y_test)
results["Linear Regression"] = lr_mae
print(f"Test MAE: ${lr_mae:,.0f}")
print("(This is our baseline — other models should beat this)")


# MODEL 2: GRADIENT BOOSTING REGRESSOR
# Key parameters (control settings):
#   n_estimators   : # of trees to build
#   learning_rate  : how much each new tree "counts" 
#   max_depth      : complexity of each individual tree
#   min_samples_leaf: minimum houses needed to create a leaf node 

print("\n" + "=" * 60)
print("MODEL 2: Gradient Boosting Regressor")
print("=" * 60)
print("(This may take 30–60 seconds to train...)")

gbr = GradientBoostingRegressor(
    n_estimators=300,       # build 300 trees
    learning_rate=0.05,     # each tree contributes 5% 
    max_depth=4,            # each tree can be at most 4 levels deep
    min_samples_leaf=5,     # each leaf must represent at least 5 houses
    random_state=42         # reproducibility — same result every run
)

gbr.fit(X_train, y_train)

gbr_mae = compute_mae_dollars(gbr, X_test, y_test)
results["Gradient Boosting"] = gbr_mae
print(f"Test MAE: ${gbr_mae:,.0f}")
print("(Expect this to be the best performer on this dataset)")


# MODEL 3: NEURAL NETWORK (MLPRegressor)
# Key parameters:
#   hidden_layer_sizes : number of neurons in each hidden layer
#                        (128, 64, 32) = 3 layers shrinking from 128 to 32 neurons
#   activation         : "relu" (Rectified Linear Unit) for regression
#   solver             : gradient-based optimizer
#   max_iter           : max training passes through the data
#   early_stopping     : stops training if validation performance stops improving
#                        (prevents overfitting)
#   validation_fraction: fraction of training data held to monitor progress

print("\n" + "=" * 60)
print("MODEL 3: Neural Network (MLPRegressor)")
print("=" * 60)
print("(This may take 1–2 minutes to train...)")

nn = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),   # 3 hidden layers
    activation="relu",                  # activation function
    solver="adam",                      # optimizer
    max_iter=500,                       # maximum epochs
    learning_rate_init=0.001,           # starting learning rate
    early_stopping=True,                # stop if val performance plateaus
    validation_fraction=0.1,            # use 10% of training data for validation
    random_state=42
)

nn.fit(X_train, y_train)

nn_mae = compute_mae_dollars(nn, X_test, y_test)
results["Neural Network"] = nn_mae
print(f"Test MAE: ${nn_mae:,.0f}")


# SUMMARY COMPARISON
print("\n" + "=" * 60)
print("MODEL COMPARISON — Test Set MAE (lower = better)")
print("=" * 60)

# Sort models by MAE from best (lowest) to worst (highest)
sorted_results = sorted(results.items(), key=lambda x: x[1])
for rank, (model_name, mae) in enumerate(sorted_results, start=1):
    print(f"  #{rank}  {model_name:<25}  MAE = ${mae:,.0f}")

best_model_name = sorted_results[0][0]
print(f"\nBest model: {best_model_name}")

# SAVE ALL 3 TRAINED MODELS
joblib.dump(lr,  "model_lr.pkl")
joblib.dump(gbr, "model_gbr.pkl")
joblib.dump(nn,  "model_nn.pkl")

print("\nSaved: model_lr.pkl, model_gbr.pkl, model_nn.pkl")
print("Step 4 complete! Proceed to step5_crossval.py")