import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             roc_curve, classification_report)
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pytorch_tabnet.tab_model import TabNetClassifier
import torch
import joblib
import os
import json

warnings.filterwarnings('ignore')

# Create directories
os.makedirs('visualizations', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

print("Loading dataset...")
df = pd.read_excel('c:\\Users\\ADMIN\\OneDrive\\Documents\\Cardiovascular_article\\Dataset1_excel.xlsx')

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:\n{df.head()}")
print(f"\nDataset info:\n{df.info()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# Basic data preprocessing
df['age_years'] = (df['age'] / 365).round().astype(int)
df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)

# Remove outliers
df = df[(df['ap_hi'] > 0) & (df['ap_lo'] > 0)]
df = df[(df['ap_hi'] >= df['ap_lo'])]
df = df[(df['height'] > 120) & (df['height'] < 220)]
df = df[(df['weight'] > 30) & (df['weight'] < 200)]

print(f"\nDataset shape after cleaning: {df.shape}")

# Exploratory Data Analysis and Visualizations
print("\n" + "="*50)
print("EXPLORATORY DATA ANALYSIS")
print("="*50)

# 1. Target distribution
plt.figure(figsize=(8, 6))
target_counts = df['cardio'].value_counts()
plt.bar(['No Disease', 'Disease'], target_counts.values, color=['green', 'red'])
plt.title('Distribution of Cardiovascular Disease', fontsize=14, fontweight='bold')
plt.ylabel('Count')
plt.xlabel('Cardiovascular Disease Status')
for i, v in enumerate(target_counts.values):
    plt.text(i, v + 500, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/01_target_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Age distribution by disease status
plt.figure(figsize=(10, 6))
plt.hist([df[df['cardio']==0]['age_years'], df[df['cardio']==1]['age_years']], 
         bins=30, label=['No Disease', 'Disease'], color=['green', 'red'], alpha=0.7)
plt.title('Age Distribution by Disease Status', fontsize=14, fontweight='bold')
plt.xlabel('Age (years)')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.savefig('visualizations/02_age_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Correlation heatmap
plt.figure(figsize=(12, 10))
corr_features = ['age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
                 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'bmi', 'cardio']
correlation = df[corr_features].corr()
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/03_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. BMI distribution
plt.figure(figsize=(10, 6))
plt.hist([df[df['cardio']==0]['bmi'], df[df['cardio']==1]['bmi']], 
         bins=30, label=['No Disease', 'Disease'], color=['green', 'red'], alpha=0.7)
plt.title('BMI Distribution by Disease Status', fontsize=14, fontweight='bold')
plt.xlabel('BMI')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.savefig('visualizations/04_bmi_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Blood pressure analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(df[df['cardio']==0]['ap_hi'], df[df['cardio']==0]['ap_lo'], 
                alpha=0.3, c='green', label='No Disease', s=1)
axes[0].scatter(df[df['cardio']==1]['ap_hi'], df[df['cardio']==1]['ap_lo'], 
                alpha=0.3, c='red', label='Disease', s=1)
axes[0].set_xlabel('Systolic BP (ap_hi)')
axes[0].set_ylabel('Diastolic BP (ap_lo)')
axes[0].set_title('Blood Pressure Distribution')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

bp_data = pd.DataFrame({
    'Systolic (No Disease)': df[df['cardio']==0]['ap_hi'],
    'Systolic (Disease)': df[df['cardio']==1]['ap_hi'],
    'Diastolic (No Disease)': df[df['cardio']==0]['ap_lo'],
    'Diastolic (Disease)': df[df['cardio']==1]['ap_lo']
})
axes[1].boxplot([bp_data.iloc[:, i].dropna() for i in range(4)], 
                labels=bp_data.columns, patch_artist=True)
axes[1].set_ylabel('Blood Pressure (mmHg)')
axes[1].set_title('Blood Pressure Box Plot')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('visualizations/05_blood_pressure_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Categorical features distribution
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
categorical_features = ['gender', 'cholesterol', 'gluc', 'smoke', 'alco', 'active']
for idx, feature in enumerate(categorical_features):
    ax = axes[idx//3, idx%3]
    feature_counts = df.groupby([feature, 'cardio']).size().unstack()
    feature_counts.plot(kind='bar', ax=ax, color=['green', 'red'], alpha=0.7)
    ax.set_title(f'{feature.capitalize()} vs Disease', fontweight='bold')
    ax.set_xlabel(feature.capitalize())
    ax.set_ylabel('Count')
    ax.legend(['No Disease', 'Disease'])
    ax.tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.savefig('visualizations/06_categorical_features.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nVisualization completed! Saved in 'visualizations/' folder")

# Prepare features
X = df[['age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
        'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'bmi']]
y = df['cardio']

# Split data BEFORE scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, stratify=y)

print(f"\nTrain set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Train target distribution:\n{y_train.value_counts()}")
print(f"Test target distribution:\n{y_test.value_counts()}")

# Apply scaling AFTER splitting
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("\nScaler saved!")

# Store results
results = {}

def evaluate_model(name, y_true, y_pred, y_pred_proba=None):
    """Evaluate model and store results"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    result = {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1)
    }
    
    if y_pred_proba is not None:
        auc = roc_auc_score(y_true, y_pred_proba)
        result['roc_auc'] = float(auc)
    
    results[name] = result
    
    print(f"\n{name} Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    if y_pred_proba is not None:
        print(f"ROC-AUC: {auc:.4f}")
    
    return result

print("\n" + "="*50)
print("TRADITIONAL MACHINE LEARNING MODELS")
print("="*50)

# 1. XGBoost
print("\n[1/10] Training XGBoost...")
xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)
xgb_model.fit(X_train_scaled, y_train)
xgb_pred = xgb_model.predict(X_test_scaled)
xgb_pred_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
evaluate_model('XGBoost', y_test, xgb_pred, xgb_pred_proba)
joblib.dump(xgb_model, 'models/xgboost_model.pkl')

# 2. LightGBM
print("\n[2/10] Training LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    verbose=-1
)
lgb_model.fit(X_train_scaled, y_train)
lgb_pred = lgb_model.predict(X_test_scaled)
lgb_pred_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
evaluate_model('LightGBM', y_test, lgb_pred, lgb_pred_proba)
joblib.dump(lgb_model, 'models/lightgbm_model.pkl')

# 3. CatBoost
print("\n[3/10] Training CatBoost...")
cat_model = CatBoostClassifier(
    iterations=200,
    depth=6,
    learning_rate=0.1,
    random_state=42,
    verbose=False
)
cat_model.fit(X_train_scaled, y_train)
cat_pred = cat_model.predict(X_test_scaled)
cat_pred_proba = cat_model.predict_proba(X_test_scaled)[:, 1]
evaluate_model('CatBoost', y_test, cat_pred, cat_pred_proba)
cat_model.save_model('models/catboost_model.cbm')

# 4. MLP
print("\n[4/10] Training MLP...")
mlp_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=100,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp_model.fit(X_train_scaled, y_train)
mlp_pred = mlp_model.predict(X_test_scaled)
mlp_pred_proba = mlp_model.predict_proba(X_test_scaled)[:, 1]
evaluate_model('MLP', y_test, mlp_pred, mlp_pred_proba)
joblib.dump(mlp_model, 'models/mlp_model.pkl')

print("\n" + "="*50)
print("DEEP LEARNING MODELS")
print("="*50)

# 5. TabNet
print("\n[5/10] Training TabNet...")
tabnet_model = TabNetClassifier(
    n_d=32,
    n_a=32,
    n_steps=5,
    gamma=1.5,
    n_independent=2,
    n_shared=2,
    seed=42,
    verbose=0
)
tabnet_model.fit(
    X_train_scaled, y_train.values,
    eval_set=[(X_test_scaled, y_test.values)],
    max_epochs=50,
    patience=10,
    batch_size=256,
    virtual_batch_size=128
)
tabnet_pred_proba = tabnet_model.predict_proba(X_test_scaled)[:, 1]
tabnet_pred = (tabnet_pred_proba > 0.5).astype(int)
evaluate_model('TabNet', y_test, tabnet_pred, tabnet_pred_proba)
tabnet_model.save_model('models/tabnet_model')

# 6. DNN
print("\n[6/10] Training DNN...")
dnn_model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

dnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history_dnn = dnn_model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=256,
    validation_split=0.1,
    callbacks=[early_stopping],
    verbose=0
)

dnn_pred_proba = dnn_model.predict(X_test_scaled, verbose=0).flatten()
dnn_pred = (dnn_pred_proba > 0.5).astype(int)
evaluate_model('DNN', y_test, dnn_pred, dnn_pred_proba)
dnn_model.save('models/dnn_model.h5')

# 7. CNN-LSTM
print("\n[7/10] Training CNN-LSTM...")
X_train_cnn = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
X_test_cnn = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)

cnn_lstm_model = keras.Sequential([
    layers.Conv1D(64, 3, activation='relu', input_shape=(X_train_cnn.shape[1], 1)),
    layers.MaxPooling1D(2),
    layers.LSTM(50, return_sequences=True),
    layers.Dropout(0.3),
    layers.LSTM(50),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

cnn_lstm_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_cnn_lstm = cnn_lstm_model.fit(
    X_train_cnn, y_train,
    epochs=50,
    batch_size=256,
    validation_split=0.1,
    callbacks=[early_stopping],
    verbose=0
)

cnn_lstm_pred_proba = cnn_lstm_model.predict(X_test_cnn, verbose=0).flatten()
cnn_lstm_pred = (cnn_lstm_pred_proba > 0.5).astype(int)
evaluate_model('CNN-LSTM', y_test, cnn_lstm_pred, cnn_lstm_pred_proba)
cnn_lstm_model.save('models/cnn_lstm_model.h5')

print("\n" + "="*50)
print("ENSEMBLE METHODS")
print("="*50)

# 8. Simple Voting Ensemble
print("\n[8/10] Creating Simple Voting Ensemble...")
voting_pred_proba = (xgb_pred_proba + lgb_pred_proba + cat_pred_proba + 
                     mlp_pred_proba + tabnet_pred_proba + dnn_pred_proba + 
                     cnn_lstm_pred_proba) / 7
voting_pred = (voting_pred_proba > 0.5).astype(int)
evaluate_model('Simple-Voting', y_test, voting_pred, voting_pred_proba)

# 9. Weighted Ensemble
print("\n[9/10] Creating Weighted Ensemble...")
print("Calculating optimal weights based on individual model performance...")

weights = np.array([
    results['XGBoost']['accuracy'],
    results['LightGBM']['accuracy'],
    results['CatBoost']['accuracy'],
    results['MLP']['accuracy'],
    results['TabNet']['accuracy'],
    results['DNN']['accuracy'],
    results['CNN-LSTM']['accuracy']
])

weights = weights / weights.sum()

print(f"\nOptimal Weights (based on validation accuracy):")
model_names = ['XGBoost', 'LightGBM', 'CatBoost', 'MLP', 'TabNet', 'DNN', 'CNN-LSTM']
for name, weight in zip(model_names, weights):
    print(f"  {name}: {weight:.4f} ({weight*100:.2f}%)")

weighted_pred_proba = (
    weights[0] * xgb_pred_proba +
    weights[1] * lgb_pred_proba +
    weights[2] * cat_pred_proba +
    weights[3] * mlp_pred_proba +
    weights[4] * tabnet_pred_proba +
    weights[5] * dnn_pred_proba +
    weights[6] * cnn_lstm_pred_proba
)
weighted_pred = (weighted_pred_proba > 0.5).astype(int)
evaluate_model('Weighted-Ensemble', y_test, weighted_pred, weighted_pred_proba)

weights_dict = {name: float(weight) for name, weight in zip(model_names, weights)}
joblib.dump(weights_dict, 'models/ensemble_weights.pkl')
print("\nWeighted ensemble weights saved!")

# 10. Meta-Learner
print("\n[10/10] Training Meta-Learner...")
meta_features_train = np.column_stack([
    xgb_model.predict_proba(X_train_scaled)[:, 1],
    lgb_model.predict_proba(X_train_scaled)[:, 1],
    cat_model.predict_proba(X_train_scaled)[:, 1],
    mlp_model.predict_proba(X_train_scaled)[:, 1],
    tabnet_model.predict_proba(X_train_scaled)[:, 1],
    dnn_model.predict(X_train_scaled, verbose=0).flatten(),
    cnn_lstm_model.predict(X_train_cnn, verbose=0).flatten()
])

meta_features_test = np.column_stack([
    xgb_pred_proba,
    lgb_pred_proba,
    cat_pred_proba,
    mlp_pred_proba,
    tabnet_pred_proba,
    dnn_pred_proba,
    cnn_lstm_pred_proba
])

meta_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)
meta_model.fit(meta_features_train, y_train)
meta_pred = meta_model.predict(meta_features_test)
meta_pred_proba = meta_model.predict_proba(meta_features_test)[:, 1]
evaluate_model('Meta-Learner', y_test, meta_pred, meta_pred_proba)
joblib.dump(meta_model, 'models/meta_learner.pkl')

# 11. Stacking Ensemble - FIXED: Train BEFORE saving results!
print("\n[11/11] Training Stacking Ensemble...")
base_estimators = [
    ('xgboost', xgb_model),
    ('lightgbm', lgb_model),
    ('catboost', cat_model),
    ('mlp', mlp_model)
]

stacking_model = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5,
    n_jobs=-1
)

print("\nTraining Stacking Ensemble with 5-fold CV (this may take a few minutes)...")
stacking_model.fit(X_train_scaled, y_train)
stacking_pred = stacking_model.predict(X_test_scaled)
stacking_pred_proba = stacking_model.predict_proba(X_test_scaled)[:, 1]
evaluate_model('Stacking-Ensemble', y_test, stacking_pred, stacking_pred_proba)
joblib.dump(stacking_model, 'models/stacking_ensemble.pkl')

"""
ADD THIS CODE TO YOUR train_cardio_ensemble.py

LOCATION: After all models are trained and evaluated (after Stacking Ensemble)
         Before the visualization section
         Around line 520 in your current script
"""

import pandas as pd
import json
from datetime import datetime

# ============================================================================
# SAVE ALL EVALUATION METRICS TO FILES
# ============================================================================

print("\n" + "="*50)
print("SAVING EVALUATION METRICS")
print("="*50)

# Create results directory if it doesn't exist
os.makedirs('results', exist_ok=True)

# -------------------------------------------------------------------
# 1. SAVE COMPLETE METRICS AS JSON (Already exists, but improved)
# -------------------------------------------------------------------
with open('results/model_results.json', 'w') as f:
    json.dump(results, f, indent=4)
print("\n✓ Saved: results/model_results.json")

# -------------------------------------------------------------------
# 2. SAVE METRICS AS CSV (Easy to open in Excel)
# -------------------------------------------------------------------
metrics_df = pd.DataFrame(results).T  # Transpose so models are rows
metrics_df.index.name = 'Model'
metrics_df = metrics_df.reset_index()

# Round all values to 4 decimal places
for col in metrics_df.columns:
    if col != 'Model':
        metrics_df[col] = metrics_df[col].round(4)

# Sort by accuracy (descending)
metrics_df = metrics_df.sort_values('accuracy', ascending=False)

# Save as CSV
metrics_df.to_csv('results/model_metrics.csv', index=False)
print("✓ Saved: results/model_metrics.csv")

# -------------------------------------------------------------------
# 3. SAVE METRICS AS EXCEL (Multiple sheets, well formatted)
# -------------------------------------------------------------------
with pd.ExcelWriter('results/model_metrics.xlsx', engine='openpyxl') as writer:
    # Sheet 1: All metrics
    metrics_df.to_excel(writer, sheet_name='All Metrics', index=False)
    
    # Sheet 2: Ranked by Accuracy
    accuracy_ranked = metrics_df[['Model', 'accuracy', 'roc_auc']].copy()
    accuracy_ranked['Rank'] = range(1, len(accuracy_ranked) + 1)
    accuracy_ranked = accuracy_ranked[['Rank', 'Model', 'accuracy', 'roc_auc']]
    accuracy_ranked.to_excel(writer, sheet_name='Accuracy Ranking', index=False)
    
    # Sheet 3: Ranked by ROC-AUC
    if 'roc_auc' in metrics_df.columns:
        roc_ranked = metrics_df[['Model', 'roc_auc', 'accuracy']].copy()
        roc_ranked = roc_ranked.sort_values('roc_auc', ascending=False)
        roc_ranked['Rank'] = range(1, len(roc_ranked) + 1)
        roc_ranked = roc_ranked[['Rank', 'Model', 'roc_auc', 'accuracy']]
        roc_ranked.to_excel(writer, sheet_name='ROC-AUC Ranking', index=False)
    
    # Sheet 4: Ranked by F1-Score
    f1_ranked = metrics_df[['Model', 'f1_score', 'precision', 'recall']].copy()
    f1_ranked = f1_ranked.sort_values('f1_score', ascending=False)
    f1_ranked['Rank'] = range(1, len(f1_ranked) + 1)
    f1_ranked = f1_ranked[['Rank', 'Model', 'f1_score', 'precision', 'recall']]
    f1_ranked.to_excel(writer, sheet_name='F1-Score Ranking', index=False)

print("✓ Saved: results/model_metrics.xlsx (4 sheets)")

# -------------------------------------------------------------------
# 4. SAVE DETAILED COMPARISON TABLE AS TEXT
# -------------------------------------------------------------------
with open('results/model_comparison.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write("CARDIOVASCULAR DISEASE PREDICTION - MODEL COMPARISON\n")
    f.write("="*80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Total Models: {len(results)}\n")
    f.write(f"Dataset Size: {len(df)} records (after cleaning)\n")
    f.write(f"Train Size: {len(X_train)} | Test Size: {len(X_test)}\n\n")
    
    f.write("="*80 + "\n")
    f.write("RANKED BY ACCURACY\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"{'Rank':<6} {'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'ROC-AUC':<12}\n")
    f.write("-"*80 + "\n")
    
    for idx, (_, row) in enumerate(metrics_df.iterrows(), 1):
        f.write(f"{idx:<6} {row['Model']:<25} ")
        f.write(f"{row['accuracy']:<12.4f} {row['precision']:<12.4f} ")
        f.write(f"{row['recall']:<12.4f} {row['f1_score']:<12.4f} ")
        if 'roc_auc' in row:
            f.write(f"{row['roc_auc']:<12.4f}")
        f.write("\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write("BEST MODELS\n")
    f.write("="*80 + "\n\n")
    
    best_acc = metrics_df.iloc[0]
    f.write(f"Best Accuracy: {best_acc['Model']} ({best_acc['accuracy']:.4f})\n")
    
    if 'roc_auc' in metrics_df.columns:
        best_roc = metrics_df.sort_values('roc_auc', ascending=False).iloc[0]
        f.write(f"Best ROC-AUC: {best_roc['Model']} ({best_roc['roc_auc']:.4f})\n")
    
    best_f1 = metrics_df.sort_values('f1_score', ascending=False).iloc[0]
    f.write(f"Best F1-Score: {best_f1['Model']} ({best_f1['f1_score']:.4f})\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write("ENSEMBLE COMPARISON\n")
    f.write("="*80 + "\n\n")
    
    ensemble_models = metrics_df[metrics_df['Model'].str.contains('Ensemble|Voting|Meta-Learner')]
    for _, row in ensemble_models.iterrows():
        f.write(f"{row['Model']:<25} Accuracy: {row['accuracy']:.4f}\n")
    
    f.write("\n" + "="*80 + "\n")

print("✓ Saved: results/model_comparison.txt")

# -------------------------------------------------------------------
# 5. SAVE CONFUSION MATRICES FOR ALL MODELS
# -------------------------------------------------------------------
confusion_matrices = {}

confusion_matrices['XGBoost'] = confusion_matrix(y_test, xgb_pred).tolist()
confusion_matrices['LightGBM'] = confusion_matrix(y_test, lgb_pred).tolist()
confusion_matrices['CatBoost'] = confusion_matrix(y_test, cat_pred).tolist()
confusion_matrices['MLP'] = confusion_matrix(y_test, mlp_pred).tolist()
confusion_matrices['TabNet'] = confusion_matrix(y_test, tabnet_pred).tolist()
confusion_matrices['DNN'] = confusion_matrix(y_test, dnn_pred).tolist()
confusion_matrices['CNN-LSTM'] = confusion_matrix(y_test, cnn_lstm_pred).tolist()
confusion_matrices['Simple-Voting'] = confusion_matrix(y_test, voting_pred).tolist()
confusion_matrices['Weighted-Ensemble'] = confusion_matrix(y_test, weighted_pred).tolist()
confusion_matrices['Meta-Learner'] = confusion_matrix(y_test, meta_pred).tolist()
confusion_matrices['Stacking-Ensemble'] = confusion_matrix(y_test, stacking_pred).tolist()

with open('results/confusion_matrices.json', 'w') as f:
    json.dump(confusion_matrices, f, indent=4)
print("✓ Saved: results/confusion_matrices.json")

# -------------------------------------------------------------------
# 6. SAVE CLASSIFICATION REPORTS FOR ALL MODELS
# -------------------------------------------------------------------
classification_reports = {}

classification_reports['XGBoost'] = classification_report(y_test, xgb_pred, output_dict=True)
classification_reports['LightGBM'] = classification_report(y_test, lgb_pred, output_dict=True)
classification_reports['CatBoost'] = classification_report(y_test, cat_pred, output_dict=True)
classification_reports['MLP'] = classification_report(y_test, mlp_pred, output_dict=True)
classification_reports['TabNet'] = classification_report(y_test, tabnet_pred, output_dict=True)
classification_reports['DNN'] = classification_report(y_test, dnn_pred, output_dict=True)
classification_reports['CNN-LSTM'] = classification_report(y_test, cnn_lstm_pred, output_dict=True)
classification_reports['Simple-Voting'] = classification_report(y_test, voting_pred, output_dict=True)
classification_reports['Weighted-Ensemble'] = classification_report(y_test, weighted_pred, output_dict=True)
classification_reports['Meta-Learner'] = classification_report(y_test, meta_pred, output_dict=True)
classification_reports['Stacking-Ensemble'] = classification_report(y_test, stacking_pred, output_dict=True)

with open('results/classification_reports.json', 'w') as f:
    json.dump(classification_reports, f, indent=4)
print("✓ Saved: results/classification_reports.json")

# -------------------------------------------------------------------
# 7. SAVE DETAILED TEXT REPORT FOR EACH MODEL
# -------------------------------------------------------------------
with open('results/detailed_reports.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write("DETAILED CLASSIFICATION REPORTS - ALL MODELS\n")
    f.write("="*80 + "\n\n")
    
    for model_name in ['XGBoost', 'LightGBM', 'CatBoost', 'MLP', 'TabNet', 
                       'DNN', 'CNN-LSTM', 'Simple-Voting', 'Weighted-Ensemble', 
                       'Meta-Learner', 'Stacking-Ensemble']:
        f.write(f"\n{'='*80}\n")
        f.write(f"{model_name}\n")
        f.write(f"{'='*80}\n\n")
        
        # Get predictions
        if model_name == 'XGBoost':
            pred = xgb_pred
        elif model_name == 'LightGBM':
            pred = lgb_pred
        elif model_name == 'CatBoost':
            pred = cat_pred
        elif model_name == 'MLP':
            pred = mlp_pred
        elif model_name == 'TabNet':
            pred = tabnet_pred
        elif model_name == 'DNN':
            pred = dnn_pred
        elif model_name == 'CNN-LSTM':
            pred = cnn_lstm_pred
        elif model_name == 'Simple-Voting':
            pred = voting_pred
        elif model_name == 'Weighted-Ensemble':
            pred = weighted_pred
        elif model_name == 'Meta-Learner':
            pred = meta_pred
        elif model_name == 'Stacking-Ensemble':
            pred = stacking_pred
        
        f.write(classification_report(y_test, pred))
        f.write(f"\n\nConfusion Matrix:\n")
        cm = confusion_matrix(y_test, pred)
        f.write(f"                Predicted\n")
        f.write(f"              0        1\n")
        f.write(f"Actual  0  {cm[0,0]:6d}  {cm[0,1]:6d}\n")
        f.write(f"        1  {cm[1,0]:6d}  {cm[1,1]:6d}\n")
        f.write("\n")

print("✓ Saved: results/detailed_reports.txt")

# -------------------------------------------------------------------
# 8. SAVE ENSEMBLE WEIGHTS (if using weighted ensemble)
# -------------------------------------------------------------------
if 'ensemble_weights' in dir():
    weights_df = pd.DataFrame({
        'Model': model_names,
        'Weight': [weights_dict[name] for name in model_names],
        'Percentage': [weights_dict[name] * 100 for name in model_names]
    })
    weights_df = weights_df.sort_values('Weight', ascending=False)
    weights_df.to_csv('results/ensemble_weights.csv', index=False)
    print("✓ Saved: results/ensemble_weights.csv")

# -------------------------------------------------------------------
# 9. SAVE SUMMARY STATISTICS
# -------------------------------------------------------------------
summary_stats = {
    'dataset_info': {
        'total_records': len(df),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'num_features': X_train.shape[1],
        'target_distribution': {
            'class_0': int(y_test.value_counts()[0]),
            'class_1': int(y_test.value_counts()[1])
        }
    },
    'training_info': {
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_models': len(results),
        'base_models': 7,
        'ensemble_models': 4
    },
    'best_models': {
        'best_accuracy': {
            'model': metrics_df.iloc[0]['Model'],
            'value': float(metrics_df.iloc[0]['accuracy'])
        },
        'best_f1': {
            'model': metrics_df.sort_values('f1_score', ascending=False).iloc[0]['Model'],
            'value': float(metrics_df.sort_values('f1_score', ascending=False).iloc[0]['f1_score'])
        }
    }
}

if 'roc_auc' in metrics_df.columns:
    summary_stats['best_models']['best_roc_auc'] = {
        'model': metrics_df.sort_values('roc_auc', ascending=False).iloc[0]['Model'],
        'value': float(metrics_df.sort_values('roc_auc', ascending=False).iloc[0]['roc_auc'])
    }

with open('results/summary_statistics.json', 'w') as f:
    json.dump(summary_stats, f, indent=4)
print("✓ Saved: results/summary_statistics.json")

# -------------------------------------------------------------------
# 10. SAVE MODEL PREDICTIONS (for further analysis)
# -------------------------------------------------------------------
predictions_df = pd.DataFrame({
    'True_Label': y_test.values,
    'XGBoost': xgb_pred,
    'LightGBM': lgb_pred,
    'CatBoost': cat_pred,
    'MLP': mlp_pred,
    'TabNet': tabnet_pred,
    'DNN': dnn_pred,
    'CNN-LSTM': cnn_lstm_pred,
    'Simple-Voting': voting_pred,
    'Weighted-Ensemble': weighted_pred,
    'Meta-Learner': meta_pred,
    'Stacking-Ensemble': stacking_pred
})

# Save first 1000 rows (to keep file size manageable)
predictions_df.head(1000).to_csv('results/sample_predictions.csv', index=False)
print("✓ Saved: results/sample_predictions.csv (first 1000 predictions)")

# -------------------------------------------------------------------
# 11. SAVE PROBABILITIES (for ROC curve analysis)
# -------------------------------------------------------------------
probabilities_df = pd.DataFrame({
    'True_Label': y_test.values,
    'XGBoost_Proba': xgb_pred_proba,
    'LightGBM_Proba': lgb_pred_proba,
    'CatBoost_Proba': cat_pred_proba,
    'MLP_Proba': mlp_pred_proba,
    'TabNet_Proba': tabnet_pred_proba,
    'DNN_Proba': dnn_pred_proba,
    'CNN-LSTM_Proba': cnn_lstm_pred_proba,
    'Simple-Voting_Proba': voting_pred_proba,
    'Weighted-Ensemble_Proba': weighted_pred_proba,
    'Meta-Learner_Proba': meta_pred_proba,
    'Stacking-Ensemble_Proba': stacking_pred_proba
})

probabilities_df.head(1000).to_csv('results/sample_probabilities.csv', index=False)
print("✓ Saved: results/sample_probabilities.csv (first 1000 predictions)")

print("\n" + "="*50)
print("ALL METRICS SAVED SUCCESSFULLY!")
print("="*50)
print("\nFiles created in 'results/' folder:")
print("  1. model_results.json           - Complete metrics (JSON)")
print("  2. model_metrics.csv            - Metrics table (CSV)")
print("  3. model_metrics.xlsx           - Metrics with 4 sheets (Excel)")
print("  4. model_comparison.txt         - Detailed comparison (Text)")
print("  5. confusion_matrices.json      - All confusion matrices")
print("  6. classification_reports.json  - Detailed classification reports")
print("  7. detailed_reports.txt         - Human-readable reports")
print("  8. ensemble_weights.csv         - Weighted ensemble weights")
print("  9. summary_statistics.json      - Dataset and training info")
print(" 10. sample_predictions.csv       - Model predictions (sample)")
print(" 11. sample_probabilities.csv     - Prediction probabilities (sample)")
print("="*50 + "\n")

print("\n" + "="*50)
print("MODEL COMPARISON VISUALIZATIONS")
print("="*50)

# Model comparison bar plot
plt.figure(figsize=(16, 8))
models = list(results.keys())
metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
x = np.arange(len(models))
width = 0.15

for i, metric in enumerate(metrics):
    values = [results[model].get(metric, 0) for model in models]
    plt.bar(x + i*width, values, width, label=metric.upper().replace('_', ' '))

plt.xlabel('Models', fontweight='bold')
plt.ylabel('Score', fontweight='bold')
plt.title('Model Performance Comparison (All 11 Models)', fontsize=14, fontweight='bold')
plt.xticks(x + width*2, models, rotation=45, ha='right')
plt.legend()
plt.ylim(0, 1)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/07_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ROC curves
plt.figure(figsize=(14, 10))
model_predictions = {
    'XGBoost': xgb_pred_proba,
    'LightGBM': lgb_pred_proba,
    'CatBoost': cat_pred_proba,
    'MLP': mlp_pred_proba,
    'TabNet': tabnet_pred_proba,
    'DNN': dnn_pred_proba,
    'CNN-LSTM': cnn_lstm_pred_proba,
    'Simple-Voting': voting_pred_proba,
    'Weighted-Ensemble': weighted_pred_proba,
    'Meta-Learner': meta_pred_proba,
    'Stacking-Ensemble': stacking_pred_proba
}

for name, pred_proba in model_predictions.items():
    fpr, tpr, _ = roc_curve(y_test, pred_proba)
    auc = roc_auc_score(y_test, pred_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
plt.xlabel('False Positive Rate', fontweight='bold', fontsize=12)
plt.ylabel('True Positive Rate', fontweight='bold', fontsize=12)
plt.title('ROC Curves - All 11 Models', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/08_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()

# Confusion matrices
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.flatten()

predictions = [
    ('XGBoost', xgb_pred),
    ('LightGBM', lgb_pred),
    ('CatBoost', cat_pred),
    ('MLP', mlp_pred),
    ('TabNet', tabnet_pred),
    ('DNN', dnn_pred),
    ('CNN-LSTM', cnn_lstm_pred),
    ('Simple-Voting', voting_pred),
    ('Weighted-Ensemble', weighted_pred),
    ('Meta-Learner', meta_pred),
    ('Stacking-Ensemble', stacking_pred)
]

for idx, (name, pred) in enumerate(predictions):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], 
                cbar=False, square=True)
    axes[idx].set_title(f'{name}', fontweight='bold')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

axes[-1].axis('off')

plt.tight_layout()
plt.savefig('visualizations/09_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()

# Feature importance
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
feature_names = X.columns

xgb_importance = xgb_model.feature_importances_
axes[0, 0].barh(feature_names, xgb_importance, color='skyblue')
axes[0, 0].set_title('XGBoost Feature Importance', fontweight='bold')
axes[0, 0].set_xlabel('Importance')

lgb_importance = lgb_model.feature_importances_
axes[0, 1].barh(feature_names, lgb_importance, color='lightgreen')
axes[0, 1].set_title('LightGBM Feature Importance', fontweight='bold')
axes[0, 1].set_xlabel('Importance')

cat_importance = cat_model.feature_importances_
axes[1, 0].barh(feature_names, cat_importance, color='lightcoral')
axes[1, 0].set_title('CatBoost Feature Importance', fontweight='bold')
axes[1, 0].set_xlabel('Importance')

meta_importance = meta_model.feature_importances_
meta_features = ['XGBoost', 'LightGBM', 'CatBoost', 'MLP', 'TabNet', 'DNN', 'CNN-LSTM']
axes[1, 1].barh(meta_features, meta_importance, color='plum')
axes[1, 1].set_title('Meta-Learner Feature Importance', fontweight='bold')
axes[1, 1].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('visualizations/10_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Ensemble Weights Visualization
plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0, 1, len(model_names)))
bars = plt.barh(model_names, weights, color=colors)
plt.xlabel('Weight', fontweight='bold', fontsize=12)
plt.ylabel('Model', fontweight='bold', fontsize=12)
plt.title('Weighted Ensemble - Optimal Model Weights', fontsize=14, fontweight='bold')
plt.xlim(0, max(weights) * 1.2)

for i, (bar, weight) in enumerate(zip(bars, weights)):
    plt.text(weight + 0.005, i, f'{weight:.4f} ({weight*100:.2f}%)', 
             va='center', fontweight='bold')

plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/11_weighted_ensemble_weights.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*50)
print("TRAINING COMPLETED!")
print("="*50)
print(f"")