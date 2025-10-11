from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import matplotlib.pyplot as plt
from .model import TimeSeriesAnomalyDetector

# ============================================================================
# PRODUCTION PIPELINE
# ============================================================================

class AnomalyDetectionPipeline:
    """
    End-to-end pipeline for anomaly detection in production.
    
    Includes:
    - Data preprocessing
    - Model training
    - Evaluation
    - Monitoring
    - Alerting
    """
    
    def __init__(self, model_path: str = 'models/production_model'):
        self.model_path = Path(model_path)
        self.detector = None
        self.alerts = []
        
    def train(self, 
              train_data: pd.DataFrame,
              timestamp_col: str = 'timestamp',
              value_col: str = 'value',
              **kwargs) -> Dict:
        """Train model on historical data"""
        
        # Extract values
        values = train_data[value_col].values
        
        # Initialize and train detector
        self.detector = TimeSeriesAnomalyDetector(**kwargs)
        history = self.detector.fit(values)
        
        # Save model
        self.detector.save(self.model_path)
        
        return history
    
    def detect_batch(self,
                    data: pd.DataFrame,
                    timestamp_col: str = 'timestamp',
                     value_col: str = 'value') -> pd.DataFrame:
        """
        Detect anomalies in batch data.
        
        Returns DataFrame with anomaly flags and scores
        """
        if self.detector is None:
            self.detector = TimeSeriesAnomalyDetector.load(self.model_path)
        
        values = data[value_col].values
        anomalies, scores = self.detector.predict(values, return_scores=True)
        
        # Create results DataFrame
        results = data.copy()
        results['is_anomaly'] = anomalies
        results['anomaly_score'] = scores
        results['threshold'] = self.detector.threshold
        
        return results
    
    def monitor_stream(self,
                      data_stream: pd.DataFrame,
                      alert_threshold: float = None,
                      alert_callback: callable = None) -> List[Dict]:
        """
        Monitor streaming data for anomalies.
        
        Args:
            data_stream: Real-time data stream
            alert_threshold: Custom threshold for alerts
            alert_callback: Function to call on alerts
            
        Returns:
            List of alert events
        """
        if self.detector is None:
            self.detector = TimeSeriesAnomalyDetector.load(self.model_path)
        
        if alert_threshold is None:
            alert_threshold = self.detector.threshold * 1.5  # 1.5x for high-priority alerts
        
        # Initialize buffer
        buffer = data_stream['value'].values[:self.detector.sequence_length]
        alerts = []
        
        # Process stream
        for idx, row in data_stream.iloc[self.detector.sequence_length:].iterrows():
            is_anomaly, score, buffer = self.detector.predict_online(
                row['value'], buffer
            )
            
            if is_anomaly:
                alert = {
                    'timestamp': row.name if isinstance(row.name, str) else str(row.name),
                    'value': float(row['value']),
                    'score': score,
                    'severity': 'high' if score > alert_threshold else 'medium'
                }
                alerts.append(alert)
                
                if alert_callback:
                    alert_callback(alert)
        
        self.alerts.extend(alerts)
        return alerts
    
    def generate_report(self, 
                       results: pd.DataFrame,
                       output_path: str = None) -> Dict:
        """Generate analysis report"""
        
        report = {
            'summary': {
                'total_points': len(results),
                'anomalies_detected': int(results['is_anomaly'].sum()),
                'anomaly_rate': float(results['is_anomaly'].mean()),
                'max_score': float(results['anomaly_score'].max()),
                'mean_score': float(results['anomaly_score'].mean())
            },
            'model_info': self.detector.training_stats,
            'anomaly_periods': []
        }
        
        # Find anomaly periods
        anomaly_indices = results[results['is_anomaly']].index
        if len(anomaly_indices) > 0:
            periods = []
            start = anomaly_indices[0]
            prev = anomaly_indices[0]
            
            for idx in anomaly_indices[1:]:
                if idx != prev + pd.Timedelta(minutes=5):  # Assuming 5-min intervals
                    periods.append({'start': str(start), 'end': str(prev)})
                    start = idx
                prev = idx
            
            periods.append({'start': str(start), 'end': str(prev)})
            report['anomaly_periods'] = periods
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report
