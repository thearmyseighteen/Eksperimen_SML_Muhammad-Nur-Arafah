import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            confusion_matrix, classification_report)
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import time
import warnings
warnings.filterwarnings('ignore')

# Setup
print("="*60)
print("MODEL PREDIKSI SANKSI PANGAN IMPOR - HYPERPARAMETER TUNING")
print("="*60)

# Setup MLflow
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Pangan_Impor_Tuning")

# Load data
print("\n[1/5] Memuat data...")
df = pd.read_csv('namadataset_preprocessing.csv', delimiter=';')
print(f"    - Data shape: {df.shape}")

# Identifikasi fitur dan target
target_col = 'Implementasi_Sanksi'
drop_cols = ['ID_Pelaku', 'Total_Skor', 'Dasar_Hukum_Referensi']
feature_cols = [col for col in df.columns if col not in drop_cols and col != target_col]

X = df[feature_cols]
y = df[target_col]

print(f"\n[2/5] Informasi Dataset:")
print(f"    - Fitur: {len(feature_cols)}")
print(f"    - Target: {y.nunique()} kelas")
print(f"    - Distribusi target (Top 10):")
for value in y.value_counts().head(10).items():
    print(f"      {value[0][:30]}: {value[1]} ({value[1]/len(y)*100:.2f}%)")

# Encode target
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Simpan mapping untuk referensi
mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print(f"\n    - Contoh mapping:")
for i, (key, val) in enumerate(list(mapping.items())[:5]):
    print(f"      {val}: {key[:50]}...")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\n[3/5] Split data:")
print(f"    - Train set: {len(X_train)}")
print(f"    - Test set: {len(X_test)}")

# Hyperparameter grid untuk dataset dengan banyak kelas
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2'],
    'class_weight': ['balanced', 'balanced_subsample', None]
}

print(f"\n[4/5] Hyperparameter tuning dengan {len(param_grid)} parameter")

# Training dengan manual logging
with mlflow.start_run(run_name="RandomForest_Tuning") as run:
    start_time = time.time()
    
    # [MANUAL LOGGING] - Log parameters
    print("\n[5/5] Logging parameters...")
    mlflow.log_params({
        "model_type": "RandomForestClassifier",
        "param_grid": str(param_grid),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "features_count": X.shape[1],
        "classes_count": y.nunique(),
        "cv_folds": 5,
        "scoring": "f1_weighted"
    })
    
    # Log feature names
    for i, feat in enumerate(feature_cols[:50]):
        mlflow.log_param(f"feature_{i}", feat)
    
    # Cross-validation strategy
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Grid Search
    print("\nRunning GridSearchCV (this may take a while)...")
    base_model = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        base_model, 
        param_grid, 
        cv=cv, 
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    
    # [MANUAL LOGGING] - Log best parameters
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_metric("best_cv_score", grid_search.best_score_)
    
    # Predictions
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)
    
    # [MANUAL LOGGING] - Calculate and log metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro')
    precision_weighted = precision_score(y_test, y_pred, average='weighted')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    recall_weighted = recall_score(y_test, y_pred, average='weighted')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_precision_macro": precision_macro,
        "test_precision_weighted": precision_weighted,
        "test_recall_macro": recall_macro,
        "test_recall_weighted": recall_weighted,
        "test_f1_macro": f1_macro,
        "test_f1_weighted": f1_weighted
    })
    
    # Training time
    training_time = time.time() - start_time
    mlflow.log_metric("training_time_seconds", training_time)
    
    print(f"\nHASIL TRAINING:")
    print(f"    - Best Parameters: {grid_search.best_params_}")
    print(f"    - Best CV Score: {grid_search.best_score_:.4f}")
    print(f"    - Test Accuracy: {accuracy:.4f}")
    print(f"    - Test F1 Macro: {f1_macro:.4f}")
    print(f"    - Test F1 Weighted: {f1_weighted:.4f}")
    
    # [ARTIFAK TAMBAHAN 1] Per-class metrics
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Log per-class metrics
    for class_name, class_metrics in report.items():
        if class_name.isdigit() or class_name in ['macro avg', 'weighted avg']:
            if isinstance(class_metrics, dict):
                for metric_name, value in class_metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"{class_name}_{metric_name}", value)
    
    # [ARTIFAK TAMBAHAN 2] Confusion Matrix
    plt.figure(figsize=(16, 14))
    
    # Handle banyak kelas
    unique_classes = np.unique(np.concatenate([y_test, y_pred]))
    if len(unique_classes) > 15:
        # Ambil 15 kelas teratas
        class_counts = pd.Series(y_test).value_counts().head(15).index
        mask = np.isin(y_test, class_counts) & np.isin(y_pred, class_counts)
        cm = confusion_matrix(y_test[mask], y_pred[mask])
        class_labels = [f"Class {int(c)}" for c in class_counts]
    else:
        cm = confusion_matrix(y_test, y_pred)
        class_labels = [f"Class {int(c)}" for c in unique_classes]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix - RandomForest with Tuning')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    cm_path = "confusion_matrix_tuning.png"
    plt.savefig(cm_path, dpi=150)
    mlflow.log_artifact(cm_path)
    
    # [ARTIFAK TAMBAHAN 3] Feature Importance
    plt.figure(figsize=(14, 10))
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:30]  # Top 30
    
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Top 30 Feature Importances')
    plt.tight_layout()
    
    fi_path = "feature_importance_tuning.png"
    plt.savefig(fi_path, dpi=150)
    mlflow.log_artifact(fi_path)
    
    # [ARTIFAK TAMBAHAN 4] Classification Report JSON
    with open("classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    mlflow.log_artifact("classification_report.json")
    
    # [ARTIFAK TAMBAHAN 5] CV Results
    cv_results = pd.DataFrame(grid_search.cv_results_)
    cv_results.to_csv("cv_results.csv", index=False)
    mlflow.log_artifact("cv_results.csv")
    
    # [ARTIFAK TAMBAHAN 6] Per-class F1 Score Plot
    plt.figure(figsize=(12, 6))
    classes = [c for c in report.keys() if c.isdigit()]
    f1_scores = [report[c]['f1-score'] for c in classes[:20]]  # Top 20
    
    plt.bar(range(len(f1_scores)), f1_scores)
    plt.xlabel('Class')
    plt.ylabel('F1 Score')
    plt.title('F1 Score per Class (Top 20)')
    plt.ylim(0, 1)
    plt.tight_layout()
    
    per_class_path = "f1_per_class.png"
    plt.savefig(per_class_path, dpi=150)
    mlflow.log_artifact(per_class_path)
    
    # Log the model
    mlflow.sklearn.log_model(best_model, "random_forest_tuned_model")
    
    run_id = run.info.run_id
    print(f"\nMLflow Run ID: {run_id}")

print("\n" + "="*60)
print("TUNING SELESAI!")
print("="*60)