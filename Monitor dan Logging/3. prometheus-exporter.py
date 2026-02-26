"""
Prometheus Exporter untuk monitoring model Prediksi Sanksi Pangan Impor

from prometheus_client import start_http_server, Gauge, Counter
import time
import random

# Metrics
cpu_usage = Gauge('cpu_usage', 'CPU Usage')
memory_usage = Gauge('memory_usage', 'Memory Usage')
http_requests = Counter('http_requests_total', 'HTTP Requests')
predictions = Counter('model_predictions_total', 'Model Predictions')

if __name__ == '__main__':
    start_http_server(8000)
    print("Prometheus exporter running on port 8000")
    
    while True:
        cpu_usage.set(random.uniform(10, 80))
        memory_usage.set(random.uniform(20, 70))
        http_requests.inc(random.randint(0, 5))
        predictions.inc(random.randint(0, 3))
        time.sleep(5)
"""

from prometheus_client import start_http_server, Gauge, Counter, Histogram
import time
import random
import psutil
import threading

# ==================== SYSTEM METRICS (3 metriks) ====================
cpu_usage = Gauge('system_cpu_usage_percent', 'CPU Usage Percentage')
memory_usage = Gauge('system_memory_usage_percent', 'Memory Usage Percentage')
disk_usage = Gauge('system_disk_usage_percent', 'Disk Usage Percentage')

# ==================== MODEL PERFORMANCE METRICS (3 metriks) ====================
model_accuracy = Gauge('model_accuracy', 'Model Accuracy')
model_f1 = Gauge('model_f1_macro', 'Model F1 Macro')
model_latency = Histogram('model_inference_latency_seconds', 'Model Inference Latency')

# ==================== PREDICTION METRICS (3 metriks) ====================
prediction_counter = Counter('model_predictions_total', 'Total predictions', ['prediction_class'])
prediction_success = Counter('model_prediction_success_total', 'Successful predictions')
prediction_failure = Counter('model_prediction_failure_total', 'Failed predictions')

# ==================== HTTP METRICS (2 metriks) ====================
http_requests_total = Counter('http_requests_total', 'Total HTTP requests', ['method', 'endpoint'])
http_request_duration = Histogram('http_request_duration_seconds', 'HTTP request duration', ['endpoint'])

# ==================== TOTAL: 11 METRIKS ====================

def update_system_metrics():
    """Update system metrics setiap 15 detik"""
    while True:
        try:
            cpu_usage.set(psutil.cpu_percent())
            memory_usage.set(psutil.virtual_memory().percent)
            disk_usage.set(psutil.disk_usage('/').percent)
        except Exception as e:
            print(f"Error updating system metrics: {e}")
        time.sleep(15)

def simulate_predictions():
    """Simulasi prediksi model"""
    classes = ['Aman', 'Peringatan', 'Penarikan', 'Penarikan+Produk', 
               'Henti+Kegiatan', 'Pengumuman+Publik']
    
    while True:
        try:
            # Simulasi latency inference
            with model_latency.time():
                time.sleep(random.uniform(0.05, 0.2))
            
            # Simulasi prediksi
            pred_class = random.choice(classes)
            prediction_counter.labels(prediction_class=pred_class).inc()
            
            # Simulasi success/failure (98% sukses)
            if random.random() > 0.98:
                prediction_failure.inc()
            else:
                prediction_success.inc()
            
            # Set metrics sesuai hasil training Anda (98.22% accuracy)
            model_accuracy.set(0.9822 + random.uniform(-0.01, 0.01))
            model_f1.set(0.9728 + random.uniform(-0.02, 0.02))
            
            # Simulasi HTTP requests
            endpoints = ['/predict', '/health', '/metrics', '/predict_batch']
            for endpoint in endpoints:
                http_requests_total.labels(method='POST', endpoint=endpoint).inc(random.randint(0, 5))
                http_request_duration.labels(endpoint=endpoint).observe(random.uniform(0.1, 0.5))
            
        except Exception as e:
            print(f"Error in simulation: {e}")
        
        time.sleep(5)

if __name__ == '__main__':
    # Start Prometheus metrics server di port 8000
    start_http_server(8000)
    print("="*60)
    print("✅ PROMETHEUS EXPORTER - PANGAN IMPOR MODEL")
    print("="*60)
    print("📊 Metrics available at: http://localhost:8000/metrics")
    print("\n🔥 METRIKS YANG TERSEDIA:")
    print("  1. system_cpu_usage_percent")
    print("  2. system_memory_usage_percent")
    print("  3. system_disk_usage_percent")
    print("  4. model_accuracy")
    print("  5. model_f1_macro")
    print("  6. model_inference_latency_seconds")
    print("  7. model_predictions_total")
    print("  8. model_prediction_success_total")
    print("  9. model_prediction_failure_total")
    print(" 10. http_requests_total")
    print(" 11. http_request_duration_seconds")
    print("="*60)
    print(f"📈 TOTAL: 11 METRIKS")
    print("="*60)
    
    # Start background threads
    threading.Thread(target=update_system_metrics, daemon=True).start()
    threading.Thread(target=simulate_predictions, daemon=True).start()
    
    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 Shutting down exporter...")