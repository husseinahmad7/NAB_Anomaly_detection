# Production Deployment Guide: Time Series Anomaly Detection

## Architecture Overview

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   Data      │────>│   Message    │────>│   Anomaly   │────>│  Alerting    │
│   Sources   │     │   Queue      │     │   Detector  │     │  & Storage   │
│  (Sensors)  │     │  (Kafka)     │     │  (Docker)   │     │ (PostgreSQL) │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                           │                     │                    │
                           │                     │                    │
                           v                     v                    v
                    ┌──────────────────────────────────────────────────┐
                    │           Monitoring & Visualization             │
                    │         (Grafana / Prometheus / MLflow)          │
                    └──────────────────────────────────────────────────┘
```

## Option 1: REST API Deployment (Simple, Low Latency)

**Best for:** Batch processing, on-demand predictions, low-medium throughput

### 1. Dockerfile

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create model directory
RUN mkdir -p /app/models

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Run application
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "4", "--timeout", "120", "api:app"]
```

### 2. FastAPI Application

```python
# api.py
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
from production_notebook import TimeSeriesAnomalyDetector
import logging
from prometheus_client import Counter, Histogram, generate_latest
from datetime import datetime

# Initialize FastAPI
app = FastAPI(title="Anomaly Detection API", version="1.0.0")

# Initialize model
detector = TimeSeriesAnomalyDetector.load('models/production_model')

# Metrics
PREDICTIONS_COUNTER = Counter('predictions_total', 'Total predictions')
ANOMALIES_COUNTER = Counter('anomalies_detected', 'Anomalies detected')
PREDICTION_DURATION = Histogram('prediction_duration_seconds', 'Prediction duration')

# Request/Response models
class PredictionRequest(BaseModel):
    values: List[float] = Field(..., min_items=100, description="Time series values")
    return_scores: bool = Field(True, description="Return anomaly scores")

class PredictionResponse(BaseModel):
    anomalies: List[bool]
    scores: Optional[List[float]]
    threshold: float
    n_anomalies: int
    anomaly_rate: float

class StreamRequest(BaseModel):
    value: float
    history: List[float] = Field(..., min_items=100)

class StreamResponse(BaseModel):
    is_anomaly: bool
    score: float
    threshold: float
    timestamp: str

# Endpoints
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": detector is not None,
        "threshold": float(detector.threshold),
        "sequence_length": detector.sequence_length
    }

@app.get("/metrics")
async def metrics():
    return generate_latest()

@app.post("/predict", response_model=PredictionResponse)
async def predict_batch(request: PredictionRequest):
    """Batch prediction endpoint"""
    try:
        with PREDICTION_DURATION.time():
            PREDICTIONS_COUNTER.inc()
            
            values = np.array(request.values)
            anomalies, scores = detector.predict(values, return_scores=request.return_scores)
            
            n_anomalies = int(anomalies.sum())
            ANOMALIES_COUNTER.inc(n_anomalies)
            
            return PredictionResponse(
                anomalies=anomalies.tolist(),
                scores=scores.tolist() if scores is not None else None,
                threshold=float(detector.threshold),
                n_anomalies=n_anomalies,
                anomaly_rate=float(anomalies.mean())
            )
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/stream", response_model=StreamResponse)
async def predict_stream(request: StreamRequest):
    """Real-time single point prediction"""
    try:
        PREDICTIONS_COUNTER.inc()
        
        history = np.array(request.history)
        is_anomaly, score, _ = detector.predict_online(request.value, history)
        
        if is_anomaly:
            ANOMALIES_COUNTER.inc()
        
        return StreamResponse(
            is_anomaly=bool(is_anomaly),
            score=float(score),
            threshold=float(detector.threshold),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logging.error(f"Stream prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 3. Docker Compose (Simple Setup)

```yaml
# docker-compose.yml
version: '3.8'

services:
  anomaly-detector:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    environment:
      - MODEL_PATH=/app/models/production_model
    restart: unless-stopped
    
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
    
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana

volumes:
  prometheus_data:
  grafana_data:
```

### 4. Deploy & Test

```bash
# Build and run
docker-compose up -d

# Test health
curl http://localhost:8000/health

# Test prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "values": [20.1, 20.3, ..., 165.2],
    "return_scores": true
  }'
```

---

## Option 2: Message Queue System (High Throughput, Scalable)

**Best for:** Real-time streaming, high throughput, distributed systems

### 1. Architecture with Kafka

```python
# kafka_consumer.py
from kafka import KafkaConsumer, KafkaProducer
import json
import numpy as np
from production_notebook import TimeSeriesAnomalyDetector
import logging
from collections import deque

class AnomalyDetectorConsumer:
    """Kafka consumer for real-time anomaly detection"""
    
    def __init__(self, 
                 bootstrap_servers: List[str],
                 input_topic: str,
                 output_topic: str,
                 model_path: str,
                 sequence_length: int = 100):
        
        # Initialize Kafka consumer
        self.consumer = KafkaConsumer(
            input_topic,
            bootstrap_servers=bootstrap_servers,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest',
            enable_auto_commit=True,
            group_id='anomaly-detector-group'
        )
        
        # Initialize Kafka producer
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        
        self.output_topic = output_topic
        
        # Load model
        self.detector = TimeSeriesAnomalyDetector.load(model_path)
        
        # Buffer for streaming detection
        self.buffer = deque(maxlen=sequence_length)
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def process_message(self, message):
        """Process single message"""
        try:
            data = message.value
            timestamp = data.get('timestamp')
            value = float(data.get('value'))
            
            # Add to buffer
            self.buffer.append(value)
            
            # Only predict when buffer is full
            if len(self.buffer) == self.buffer.maxlen:
                is_anomaly, score, _ = self.detector.predict_online(
                    value, 
                    np.array(list(self.buffer)[:-1])
                )
                
                # Create result
                result = {
                    'timestamp': timestamp,
                    'value': value,
                    'is_anomaly': bool(is_anomaly),
                    'anomaly_score': float(score),
                    'threshold': float(self.detector.threshold),
                    'severity': 'high' if score > self.detector.threshold * 1.5 else 'medium'
                }
                
                # Send to output topic
                self.producer.send(self.output_topic, result)
                
                # Log anomalies
                if is_anomaly:
                    self.logger.warning(
                        f"ANOMALY DETECTED: {timestamp} - "
                        f"Score: {score:.4f} ({result['severity']})"
                    )
                    
        except Exception as e:
            self.logger.error(f"Error processing message: {str(e)}")
    
    def run(self):
        """Start consuming messages"""
        self.logger.info("Starting anomaly detector consumer...")
        
        try:
            for message in self.consumer:
                self.process_message(message)
        except KeyboardInterrupt:
            self.logger.info("Shutting down...")
        finally:
            self.consumer.close()
            self.producer.close()

if __name__ == "__main__":
    consumer = AnomalyDetectorConsumer(
        bootstrap_servers=['kafka:9092'],
        input_topic='sensor-data',
        output_topic='anomaly-alerts',
        model_path='models/production_model'
    )
    consumer.run()
```

### 2. Docker Compose with Kafka

```yaml
# docker-compose-kafka.yml
version: '3.8'

services:
  zookeeper:
    image: confluentinc/cp-zookeeper:latest
    environment:
      ZOOKEEPER_CLIENT_PORT: 2181
      ZOOKEEPER_TICK_TIME: 2000
    ports:
      - "2181:2181"

  kafka:
    image: confluentinc/cp-kafka:latest
    depends_on:
      - zookeeper
    ports:
      - "9092:9092"
    environment:
      KAFKA_BROKER_ID: 1
      KAFKA_ZOOKEEPER_CONNECT: zookeeper:2181
      KAFKA_ADVERTISED_LISTENERS: PLAINTEXT://kafka:9092
      KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR: 1

  anomaly-detector:
    build: .
    depends_on:
      - kafka
    volumes:
      - ./models:/app/models
    environment:
      - KAFKA_BROKERS=kafka:9092
      - INPUT_TOPIC=sensor-data
      - OUTPUT_TOPIC=anomaly-alerts
    command: python kafka_consumer.py
    deploy:
      replicas: 3  # Scale for high throughput

  postgres:
    image: postgres:14
    environment:
      POSTGRES_DB: anomaly_detection
      POSTGRES_USER: admin
      POSTGRES_PASSWORD: secure_password
    volumes:
      - postgres_data:/var/lib/postgresql/data
    ports:
      - "5432:5432"

  alert-processor:
    build: .
    depends_on:
      - kafka
      - postgres
    command: python alert_processor.py
    environment:
      - KAFKA_BROKERS=kafka:9092
      - ALERTS_TOPIC=anomaly-alerts
      - DB_URL=postgresql://admin:secure_password@postgres:5432/anomaly_detection

volumes:
  postgres_data:
```

### 3. Alert Processor

```python
# alert_processor.py
from kafka import KafkaConsumer
import psycopg2
from psycopg2.extras import execute_values
import json
import logging
from typing import Dict
import smtplib
from email.mime.text import MIMEText

class AlertProcessor:
    """Process anomaly alerts and store/notify"""
    
    def __init__(self, kafka_brokers, alerts_topic, db_url):
        self.consumer = KafkaConsumer(
            alerts_topic,
            bootstrap_servers=kafka_brokers,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            group_id='alert-processor-group'
        )
        
        self.conn = psycopg2.connect(db_url)
        self._init_db()
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _init_db(self):
        """Initialize database schema"""
        with self.conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS anomalies (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMP NOT NULL,
                    value FLOAT NOT NULL,
                    anomaly_score FLOAT NOT NULL,
                    severity VARCHAR(20),
                    processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_timestamp ON anomalies(timestamp);
                CREATE INDEX IF NOT EXISTS idx_severity ON anomalies(severity);
            """)
            self.conn.commit()
    
    def store_anomaly(self, alert: Dict):
        """Store anomaly in database"""
        with self.conn.cursor() as cur:
            cur.execute("""
                INSERT INTO anomalies (timestamp, value, anomaly_score, severity)
                VALUES (%s, %s, %s, %s)
            """, (
                alert['timestamp'],
                alert['value'],
                alert['anomaly_score'],
                alert['severity']
            ))
            self.conn.commit()
    
    def send_alert(self, alert: Dict):
        """Send email/Slack alert for high severity"""
        if alert['severity'] == 'high':
            # Example: Send email
            self.logger.critical(
                f"HIGH SEVERITY ANOMALY: {alert['timestamp']} - "
                f"Score: {alert['anomaly_score']:.4f}"
            )
            # Implement email/Slack notification here
    
    def run(self):
        """Start processing alerts"""
        self.logger.info("Starting alert processor...")
        
        try:
            for message in self.consumer:
                alert = message.value
                if alert['is_anomaly']:
                    self.store_anomaly(alert)
                    self.send_alert(alert)
        except KeyboardInterrupt:
            self.logger.info("Shutting down...")
        finally:
            self.consumer.close()
            self.conn.close()

if __name__ == "__main__":
    processor = AlertProcessor(
        kafka_brokers=['kafka:9092'],
        alerts_topic='anomaly-alerts',
        db_url='postgresql://admin:secure_password@postgres:5432/anomaly_detection'
    )
    processor.run()
```

---

## Requirements Files

```txt
# requirements.txt
tensorflow==2.15.0
numpy==1.24.3
pandas==2.1.0
scikit-learn==1.3.0
fastapi==0.104.1
uvicorn[standard]==0.24.0
gunicorn==21.2.0
kafka-python==2.0.2
psycopg2-binary==2.9.9
prometheus-client==0.19.0
python-dotenv==1.0.0
pydantic==2.5.0
requests==2.31.0
```

---

## Deployment Decision Matrix

| Feature | REST API | Kafka Queue |
|---------|----------|-------------|
| **Latency** | Low (ms) | Medium (10-100ms) |
| **Throughput** | Medium | High |
| **Scalability** | Horizontal (load balancer) | Excellent (consumer groups) |
| **Complexity** | Low | Medium-High |
| **Best for** | Batch, on-demand | Real-time streaming |
| **Cost** | Lower | Higher |

## Recommendation

- **Start with REST API** if:
  - Processing < 1000 requests/second
  - Batch processing is acceptable
  - Simple architecture preferred

- **Use Kafka** if:
  - Real-time streaming required
  - High throughput (>1000/sec)
  - Multiple consumers needed
  - Fault tolerance critical

## Monitoring & Observability

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'anomaly-detector'
    static_configs:
      - targets: ['anomaly-detector:8000']
```

Access Grafana dashboards at `http://localhost:3000` to visualize:
- Prediction latency
- Anomaly detection rate
- Model performance metrics
- System resource usage