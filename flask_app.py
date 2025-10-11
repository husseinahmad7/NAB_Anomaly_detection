from flask import Flask, request, jsonify
import numpy as np
from pipeline import AnomalyDetectionPipeline

app = Flask(__name__)
pipeline = AnomalyDetectionPipeline(model_path='models/production_model')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_loaded': pipeline.detector is not None})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    values = np.array(data['values'])
    
    anomalies, scores = pipeline.detector.predict(values)
    
    return jsonify({
        'anomalies': anomalies.tolist(),
        'scores': scores.tolist(),
        'threshold': float(pipeline.detector.threshold)
    })

@app.route('/predict_point', methods=['POST'])
def predict_point():
    data = request.json
    new_point = float(data['value'])
    history = np.array(data['history'])
    
    is_anomaly, score, _ = pipeline.detector.predict_online(new_point, history)
    
    return jsonify({
        'is_anomaly': bool(is_anomaly),
        'score': float(score),
        'threshold': float(pipeline.detector.threshold)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)