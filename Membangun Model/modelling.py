"""
File untuk melatih model Prediksi Sanksi Pangan Impor dengan MLflow
Menggunakan autolog - Basic Level
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# Setup
print("="*60)
print("MODEL PREDIKSI SANKSI PANGAN IMPOR - BASIC LEVEL")
print("="*60)

# Setup MLflow
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Pangan_Impor_Basic")

# Load data
print("\n[1/4] Memuat data...")
df = pd.read_csv('namadataset_preprocessing.csv', delimiter=';')
print(f"    - Data shape: {df.shape}")
print(f"    - Columns: {list(df.columns)}")

# Identifikasi fitur dan target
target_col = 'Implementasi_Sanksi'

# Kolom yang akan di-drop (ID dan Total_Skor karena redundan)
drop_cols = ['ID_Pelaku', 'Total_Skor', 'Dasar_Hukum_Referensi']
feature_cols = [col for col in df.columns if col not in drop_cols and col != target_col]

X = df[feature_cols]
y = df[target_col]

print(f"\n[2/4] Informasi Dataset:")
print(f"    - Fitur: {len(feature_cols)}")
print(f"    - Target: {y.nunique()} kelas")
print(f"    - Distribusi target:")
for value in y.value_counts().head(10).items():
    print(f"      {value[0][:30]}... : {value[1]}")

# Encode target
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\n[3/4] Split data:")
print(f"    - Train set: {len(X_train)}")
print(f"    - Test set: {len(X_test)}")

# Training dengan autolog
print("\n[4/4] Training model dengan MLflow autolog...")

with mlflow.start_run(run_name="RandomForest_Basic") as run:
    # Enable autolog
    mlflow.sklearn.autolog()
    
    # Log dataset info manually
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("test_size", len(X_test))
    mlflow.log_param("features_count", X.shape[1])
    mlflow.log_param("classes_count", y.nunique())
    mlflow.log_param("features", str(list(feature_cols)))
    
    # Train model dengan class_weight untuk imbalance
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Manual metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro')
    precision_weighted = precision_score(y_test, y_pred, average='weighted')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    recall_weighted = recall_score(y_test, y_pred, average='weighted')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    # Log metrics manually
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_precision_macro", precision_macro)
    mlflow.log_metric("test_precision_weighted", precision_weighted)
    mlflow.log_metric("test_recall_macro", recall_macro)
    mlflow.log_metric("test_recall_weighted", recall_weighted)
    mlflow.log_metric("test_f1_macro", f1_macro)
    mlflow.log_metric("test_f1_weighted", f1_weighted)
    
    print("\nHASIL TRAINING:")
    print(f"    - Accuracy: {accuracy:.4f}")
    print(f"    - F1 Macro: {f1_macro:.4f}")
    print(f"    - F1 Weighted: {f1_weighted:.4f}")
    
    # Create confusion matrix
    plt.figure(figsize=(14, 12))
    
    # Get top classes untuk visualisasi (max 20 kelas)
    unique_classes = np.unique(np.concatenate([y_test, y_pred]))
    if len(unique_classes) > 20:
        # Ambil 20 kelas teratas berdasarkan frekuensi
        class_counts = pd.Series(y_test).value_counts().head(20).index
        mask = np.isin(y_test, class_counts) & np.isin(y_pred, class_counts)
        cm = confusion_matrix(y_test[mask], y_pred[mask])
        class_labels = [f"Class {int(c)}" for c in class_counts]
    else:
        cm = confusion_matrix(y_test, y_pred)
        class_labels = [f"Class {int(c)}" for c in unique_classes]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels[:10] if len(class_labels) > 10 else class_labels,
                yticklabels=class_labels[:10] if len(class_labels) > 10 else class_labels)
    plt.title('Confusion Matrix - RandomForest Basic')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Save plot
    cm_path = "confusion_matrix_basic.png"
    plt.savefig(cm_path, dpi=150)
    mlflow.log_artifact(cm_path)
    print(f"    - Confusion matrix saved")
    
    # Feature importance plot
    plt.figure(figsize=(12, 8))
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]  # Top 20
    
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Feature Importances')
    plt.tight_layout()
    
    fi_path = "feature_importance_basic.png"
    plt.savefig(fi_path, dpi=150)
    mlflow.log_artifact(fi_path)
    
    run_id = run.info.run_id
    print(f"\nMLflow Run ID: {run_id}")

print("\n" + "="*60)
print("TRAINING SELESAI!")
print("="*60)
print("\nUntuk melihat hasil di MLflow UI:")
print("    mlflow ui")
print("    Buka browser: http://localhost:5000")