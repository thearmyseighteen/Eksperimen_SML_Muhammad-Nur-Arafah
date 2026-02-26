"""
File untuk serving model Prediksi Sanksi Pangan Impor dengan monitoring
"""

from flask import Flask, request, jsonify
import mlflow.pyfunc
import pandas as pd
import numpy as np
import time
import os
import joblib
import argparse
from prometheus_client import start_http_server, Counter, Histogram, Gauge, generate_latest
import threading

app = Flask(__name__)

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=5000, help='Port untuk Flask app')
args = parser.parse_args()

# ==================== LOAD MODEL ====================
model_path = os.environ.get('MODEL_PATH', 'models/pangan_model')
label_encoder_path = os.environ.get('LABEL_ENCODER_PATH', 'models/label_encoder.pkl')

try:
    model = mlflow.pyfunc.load_model(model_path)
    label_encoder = joblib.load(label_encoder_path)
    print(f"✅ Model loaded from {model_path}")
    print(f"✅ Label encoder loaded from {label_encoder_path}")
except Exception as e:
    print(f"⚠️ Warning: Could not load model: {e}")
    print("Menggunakan dummy model untuk testing")
    model = None
    label_encoder = None

# Feature names dari dataset Anda
feature_names = ['Izin Edar', 'Uji Laboratorium', 'Respons (Mens Rea)', 
                 'Volume Barang', 'Residivis', 'Klasifikasi Sarana', 
                 'Sebaran Produk', 'Status Subjek']

# ==================== PROMETHEUS METRICS ====================
# HTTP metrics
http_requests_total = Counter('http_requests_total', 'Total HTTP requests', ['method', 'endpoint'])
http_request_duration = Histogram('http_request_duration_seconds', 'HTTP request duration', ['endpoint'])

# Prediction metrics
predictions_total = Counter('model_predictions_total', 'Total predictions', ['prediction_class'])
prediction_success = Counter('model_prediction_success_total', 'Successful predictions')
prediction_failure = Counter('model_prediction_failure_total', 'Failed predictions')
model_accuracy = Gauge('model_accuracy', 'Model Accuracy')

# Business metrics
high_risk_predictions = Counter('high_risk_predictions_total', 'High risk sanctions predicted')

@app.route('/health', methods=['GET'])
def health():
    http_requests_total.labels(method='GET', endpoint='/health').inc()
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'encoder_loaded': label_encoder is not None,
        'accuracy': 0.9822,
        'port': args.port
    })

@app.route('/version', methods=['GET'])
def version():
    http_requests_total.labels(method='GET', endpoint='/version').inc()
    return jsonify({
        'version': '1.0.0',
        'model_type': 'RandomForest',
        'accuracy': 0.9822,
        'f1_score': 0.9728
    })

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    http_requests_total.labels(method='POST', endpoint='/predict').inc()
    
    try:
        data = request.get_json()
        
        # Convert ke DataFrame
        df = pd.DataFrame([data])
        
        # Pastikan semua feature ada
        for feat in feature_names:
            if feat not in df.columns:
                df[feat] = 0
        
        df = df[feature_names]
        
        # Inference
        if model:
            prediction_proba = model.predict_proba(df)[0]
            prediction_class_idx = np.argmax(prediction_proba)
            confidence = prediction_proba[prediction_class_idx]
            
            if label_encoder:
                prediction_class = label_encoder.inverse_transform([prediction_class_idx])[0]
            else:
                prediction_class = f"Class_{prediction_class_idx}"
        else:
            # Dummy prediction untuk testing
            classes = ['Aman (Tidak Ada Sanksi)', 
                      '(a) Peringatan Tertulis',
                      '(b) Penarikan Produk',
                      '(b) Penarikan + (c) Pemusnahan Produk',
                      '(d) Henti Kegiatan + (e) Pencabutan Sertifikat',
                      '(g) Pengumuman Publik + (h) Koordinasi Lintas Sektor']
            prediction_class = np.random.choice(classes)
            confidence = np.random.uniform(0.7, 0.99)
        
        # Record metrics
        predictions_total.labels(prediction_class=str(prediction_class)).inc()
        prediction_success.inc()
        
        # Track high risk predictions
        if "henti kegiatan" in str(prediction_class).lower() or "pencabutan" in str(prediction_class).lower():
            high_risk_predictions.inc()
        
        # Calculate latency
        latency = time.time() - start_time
        http_request_duration.labels(endpoint='/predict').observe(latency)
        
        # Set model accuracy
        model_accuracy.set(0.9822)
        
        return jsonify({
            'prediction': str(prediction_class),
            'confidence': float(confidence),
            'risk_level': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low',
            'latency_seconds': latency,
            'port': args.port
        })
    
    except Exception as e:
        prediction_failure.inc()
        return jsonify({'error': str(e)}), 400

@app.route('/metrics', methods=['GET'])
def metrics():
    http_requests_total.labels(method='GET', endpoint='/metrics').inc()
    return generate_latest()

if __name__ == '__main__':
    # Start Prometheus metrics server di port 8001
    threading.Thread(target=lambda: start_http_server(8001), daemon=True).start()
    print("="*60)
    print("✅ FLASK APP - PANGAN IMPOR MODEL SERVING")
    print("="*60)
    print(f"📌 Model serving: http://localhost:{args.port}")
    print(f"📊 Prometheus metrics: http://localhost:8001/metrics")
    print("\n📋 Endpoints:")
    print(f"   GET  /health      - Health check")
    print(f"   GET  /version     - Version info")
    print(f"   POST /predict     - Single prediction")
    print(f"   GET  /metrics     - Prometheus metrics")
    print("="*60)
    
    # Start Flask app
    app.run(host='0.0.0.0', port=args.port, debug=False)