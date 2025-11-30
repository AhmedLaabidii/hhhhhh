# Stroke model training script
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

import joblib
from preprocessing import load_csv, clean_categorical_whitespace, fill_missing, drop_dupes, fix_column_types, split_train_test
from utils import compute_optimal_threshold
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

DATA_PATH = 'data/train_cleaned.csv'
MODEL_PATH = 'model/pipeline.joblib'
TARGET = 'stroke'
NUM_COLS = ['age', 'avg_glucose_level', 'bmi']
CAT_COLS = ['gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

print('Loading data...')
df = load_csv(DATA_PATH)
if df.empty:
    raise RuntimeError('Loaded empty dataset!')
df = clean_categorical_whitespace(df, CAT_COLS)
df = fill_missing(df, NUM_COLS, CAT_COLS)
df = drop_dupes(df)
df = fix_column_types(df, NUM_COLS, CAT_COLS)
df['hypertension'] = pd.to_numeric(df['hypertension'], errors='coerce').fillna(0).astype(int)

def bmi_category(bmi):
    if bmi < 18.5:
        return 'underweight'
    elif bmi < 25:
        return 'normal'
    elif bmi < 30:
        return 'overweight'
    else:
        return 'obese'
df['bmi_category'] = df['bmi'].apply(bmi_category)

# Feature engineering
df['age_bin'] = pd.cut(df['age'], bins=[0, 18, 40, 60, 120], labels=['child', 'young_adult', 'middle_aged', 'senior'])
df['glucose_bin'] = pd.cut(df['avg_glucose_level'], bins=[0, 90, 140, 200, 300], labels=['low', 'normal', 'high', 'very_high'])
df['age_bmi'] = df['age'] * df['bmi']
df['glucose_hypertension'] = df['avg_glucose_level'] * df['hypertension']
rare_work_types = df['work_type'].value_counts()[df['work_type'].value_counts() < 100].index
df['work_type_grouped'] = df['work_type'].apply(lambda x: 'rare' if x in rare_work_types else x)
CAT_COLS_FE = CAT_COLS + ['bmi_category', 'age_bin', 'glucose_bin', 'work_type_grouped']

print('Splitting train/test...')


# Use engineered categorical columns for split
X_train, X_test, y_train, y_test = split_train_test(df, TARGET)
if len(X_train) == 0 or len(X_test) == 0:
    raise RuntimeError('Train/test split failed: no data')

from sklearn.pipeline import Pipeline
preproc = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), NUM_COLS),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), CAT_COLS_FE)
])
X_train_enc = preproc.fit_transform(X_train)
X_test_enc = preproc.transform(X_test)

import joblib

from preprocessing import load_csv, clean_categorical_whitespace, fill_missing, drop_dupes, fix_column_types, split_train_test
from utils import compute_optimal_threshold
from imblearn.over_sampling import SMOTE

# Additional models
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from lightgbm import LGBMClassifier

DATA_PATH = 'data/train_cleaned.csv'
# Where we save the trained pipeline (preprocessing + XGBoost)
MODEL_PATH = 'model/pipeline.joblib'  # Used by the app for predictions
TARGET = 'stroke'

# Columns
NUM_COLS = ['age', 'avg_glucose_level', 'bmi']
CAT_COLS = ['gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

print('Loading data...')
df = load_csv(DATA_PATH)
if df.empty:
    raise RuntimeError('Loaded empty dataset!')

df = clean_categorical_whitespace(df, CAT_COLS)
df = fill_missing(df, NUM_COLS, CAT_COLS)
df = drop_dupes(df)
df = fix_column_types(df, NUM_COLS, CAT_COLS)
# Ensure hypertension is numeric for feature engineering
df['hypertension'] = pd.to_numeric(df['hypertension'], errors='coerce').fillna(0).astype(int)

def bmi_category(bmi):
    if bmi < 18.5:
        return 'underweight'
    elif bmi < 25:
        return 'normal'
    elif bmi < 30:
        return 'overweight'
    else:
        return 'obese'
df['bmi_category'] = df['bmi'].apply(bmi_category)

# Apply SMOTE for class balancing on encoded data
# Apply SMOTE for class balancing on encoded data
print('Applying SMOTE for class balancing...')
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_enc, y_train)


neg, pos = np.bincount(y_train)
if pos == 0:
    print('Warning: no positive samples in training set')
scale_pos_weight = neg / pos if pos > 0 else 1
print(f'scale_pos_weight: {scale_pos_weight:.2f}')

print('Ready to train model...')


# Hyperparameter grid for XGBoost

# Expanded hyperparameter grid for XGBoost
param_grid = {
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.05],
    'n_estimators': [200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0, 0.1],
    'reg_lambda': [1]
}

# Hyperparameter grid for LightGBM
param_grid_lgbm = {
    'clf__max_depth': [3, 5, 7, 9],
    'clf__learning_rate': [0.005, 0.01, 0.05, 0.1, 0.2],
    'clf__n_estimators': [100, 200, 300],
    'clf__subsample': [0.7, 0.8, 0.9, 1.0],
    'clf__colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'clf__reg_alpha': [0, 0.01, 0.1, 1],
    'clf__reg_lambda': [0.5, 1, 2]
}

# Hyperparameter grid for RandomForest

param_grid_rf = {
    'clf__max_depth': [3, 5, 7, 9, None],
    'clf__n_estimators': [100, 200, 300],
    'clf__min_samples_split': [2, 5, 10],
    'clf__min_samples_leaf': [1, 2, 4],
    'clf__max_features': ['auto', 'sqrt', 'log2']
}

# === Model training, evaluation, and saving ===
def save_model_bundle(preprocessor, model, feature_names, threshold, target):
    print("Attempting to save model bundle...")
    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "feature_names": feature_names,
        "threshold": threshold,
        "target": target
    }
    joblib.dump(bundle, "model_bundle.joblib")
    print("Saved model_bundle.joblib successfully.")

print("Training XGBoost model...")
model = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric="auc",
    random_state=42
)
model.fit(X_train_res, y_train_res)
print("Model training complete.")

print("Evaluating model...")
y_pred_proba = model.predict_proba(X_test_enc)[:, 1]
auc = roc_auc_score(y_test, y_pred_proba)
print(f"Test AUC: {auc:.4f}")

threshold = compute_optimal_threshold(y_test, y_pred_proba)
print(f"Optimal threshold: {threshold:.4f}")

feature_names = X_train.columns.tolist()
save_model_bundle(preproc, model, feature_names, threshold, TARGET)

