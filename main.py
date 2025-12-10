import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ==========================================
# 1. DATA LOADING & PREPROCESSING
# ==========================================
# NOTE: The dataset must be in the same directory as this script
path = 'ai4i2020.csv' 
df = pd.read_csv(path)

# --- Data Cleaning ---
# Dropping identifiers and specific failure type columns to prevent data leakage
cols_to_drop = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
df_clean = df.drop(cols_to_drop, axis=1)

# --- Encoding ---
# One-Hot Encoding for 'Type' categorical column
df_clean = pd.get_dummies(df_clean, columns=['Type'], prefix='Type', dtype=int)

# --- Scaling ---
# Standardizing numerical features (Essential for MLP convergence)
cols_to_scale = ['Air temperature [K]', 'Process temperature [K]',
                 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
scaler = StandardScaler()
df_clean[cols_to_scale] = scaler.fit_transform(df_clean[cols_to_scale])

# Defining Features (X) and Target (y)
X = df_clean.drop('Machine failure', axis=1)
y = df_clean['Machine failure']

print("Data processed. Starting automated Grid Search...")

# ==========================================
# 2. HYPERPARAMETER TUNING (GRID SEARCH)
# ==========================================

# 10-Fold Cross-Validation strategy (No random seed)
cv_strategy = KFold(n_splits=10, shuffle=True, random_state=None)

# --- MODEL 1: DECISION TREE ---
print("\n>>> 1. Tuning Decision Tree...")

tree_params = {
    'criterion': ['gini', 'entropy', 'log_loss'],
    'max_depth': [7, 8, 9, 10, 12, 15],
    'class_weight': [None, 'balanced']
}

# n_jobs=-1 uses all available processor cores
tree_grid = GridSearchCV(estimator=DecisionTreeClassifier(),
                         param_grid=tree_params,
                         cv=cv_strategy,
                         scoring='f1',
                         n_jobs=-1)

tree_grid.fit(X, y)

print(f"Tree - Best F1 Score: {tree_grid.best_score_:.4f}")
print(f"Tree - Best Params: {tree_grid.best_params_}")


# --- MODEL 2: MLP (NEURAL NETWORK) ---
print("\n>>> 2. Tuning MLP (This may take time)...")

mlp_params = {
    'hidden_layer_sizes': [(100,), (50, 50), (25, 25, 25, 25)],
    'activation': ['relu', 'tanh'],
    'learning_rate_init': [0.001, 0.01]
}

mlp_grid = GridSearchCV(estimator=MLPClassifier(max_iter=300),
                        param_grid=mlp_params,
                        cv=cv_strategy,
                        scoring='f1',
                        n_jobs=-1)

mlp_grid.fit(X, y)

print(f"MLP - Best F1 Score: {mlp_grid.best_score_:.4f}")
print(f"MLP - Best Params: {mlp_grid.best_params_}")

# ==========================================
# 3. FINAL SUMMARY
# ==========================================
print("\n" + "="*40)
print("FINAL RESULTS")
print(f"Decision Tree Best F1: {tree_grid.best_score_:.4f}")
print(f"MLP Best F1:           {mlp_grid.best_score_:.4f}")
print("="*40)
