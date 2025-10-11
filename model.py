import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# PRODUCTION MODEL CLASS
# ============================================================================

class TimeSeriesAnomalyDetector:
    """
    Production-ready time series anomaly detection using LSTM autoencoder.
    
    Usage:
        # Training
        detector = TimeSeriesAnomalyDetector(sequence_length=100)
        detector.fit(train_data, epochs=50)
        detector.save('models/anomaly_detector')
        
        # Inference
        detector = TimeSeriesAnomalyDetector.load('models/anomaly_detector')
        anomalies, scores = detector.predict(new_data)
    """
    
    def __init__(self, 
                 sequence_length: int = 100,
                 threshold_percentile: float = 99.9,
                 architecture: str = 'bidirectional'):
        """
        Initialize detector.
        
        Args:
            sequence_length: Length of sliding window sequences
            threshold_percentile: Percentile of training MSE for threshold
            architecture: Model architecture ('simple', 'bidirectional', 'deep')
        """
        self.sequence_length = sequence_length
        self.threshold_percentile = threshold_percentile
        self.architecture = architecture
        self.model = None
        self.scaler = StandardScaler()
        self.threshold = None
        self.training_stats = {}
        
    def _build_model(self) -> Model:
        """Build LSTM autoencoder model"""
        encoder_inputs = layers.Input(shape=(self.sequence_length, 1))
        
        if self.architecture == 'simple':
            encoder = layers.LSTM(64, return_sequences=True)(encoder_inputs)
            encoder = layers.LSTM(32, return_sequences=False)(encoder)
            encoder = layers.RepeatVector(self.sequence_length)(encoder)
            decoder = layers.LSTM(32, return_sequences=True)(encoder)
            decoder = layers.LSTM(64, return_sequences=True)(decoder)
            
        elif self.architecture == 'bidirectional':
            encoder = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(encoder_inputs)
            encoder = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(encoder)
            encoder = layers.Bidirectional(layers.LSTM(16, return_sequences=False))(encoder)
            encoder = layers.RepeatVector(self.sequence_length)(encoder)
            decoder = layers.Bidirectional(layers.LSTM(16, return_sequences=True))(encoder)
            decoder = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(decoder)
            decoder = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(decoder)
            
        elif self.architecture == 'deep':
            encoder = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(encoder_inputs)
            encoder = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(encoder)
            encoder = layers.Bidirectional(layers.LSTM(32, return_sequences=False))(encoder)
            encoder = layers.RepeatVector(self.sequence_length)(encoder)
            decoder = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(encoder)
            decoder = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(decoder)
            decoder = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(decoder)
        
        decoder_outputs = layers.TimeDistributed(layers.Dense(1))(decoder)
        model = Model(encoder_inputs, decoder_outputs)
        model.compile(optimizer='adam', loss='mse')
        
        return model
    
    def _create_sequences(self, data: np.ndarray) -> np.ndarray:
        """Create sliding window sequences"""
        sequences = []
        for i in range(len(data) - self.sequence_length + 1):
            sequences.append(data[i:i + self.sequence_length])
        return np.array(sequences)
    
    def _expand_anomalies(self, sequence_anomalies: np.ndarray, 
                         data_length: int) -> np.ndarray:
        """Expand sequence-level anomalies to point-level"""
        anomaly_mask = np.zeros(data_length, dtype=bool)
        for i, is_anomaly in enumerate(sequence_anomalies):
            if is_anomaly:
                start_idx = i
                end_idx = min(i + self.sequence_length, data_length)
                anomaly_mask[start_idx:end_idx] = True
        return anomaly_mask
    
    def fit(self, 
            data: np.ndarray,
            epochs: int = 50,
            batch_size: int = 32,
            validation_split: float = 0.2,
            verbose: int = 1) -> Dict:
        """
        Train the anomaly detection model.
        
        Args:
            data: Training data (n_samples, 1) or (n_samples,)
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Validation split ratio
            verbose: Verbosity level
            
        Returns:
            Training history dictionary
        """
        # Reshape if necessary
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        # Normalize
        data_scaled = self.scaler.fit_transform(data)
        
        # Create sequences
        sequences = self._create_sequences(data_scaled)
        
        # Build and train model
        self.model = self._build_model()
        
        history = self.model.fit(
            sequences, sequences,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=verbose
        )
        
        # Calculate threshold
        predictions = self.model.predict(sequences, verbose=0)
        mse = np.mean(np.power(sequences - predictions, 2), axis=(1, 2))
        self.threshold = np.percentile(mse, self.threshold_percentile)
        
        # Store training statistics
        self.training_stats = {
            'final_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'threshold': float(self.threshold),
            'mse_mean': float(np.mean(mse)),
            'mse_std': float(np.std(mse)),
            'mse_min': float(np.min(mse)),
            'mse_max': float(np.max(mse)),
            'n_sequences': len(sequences),
            'training_date': datetime.now().isoformat()
        }
        
        return history.history
    
    def predict(self, 
                data: np.ndarray,
                return_scores: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Detect anomalies in new data.
        
        Args:
            data: Input data (n_samples, 1) or (n_samples,)
            return_scores: Whether to return anomaly scores
            
        Returns:
            anomaly_mask: Boolean array indicating anomalies
            scores: Optional anomaly scores (MSE values)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        # Reshape if necessary
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        # Normalize
        data_scaled = self.scaler.transform(data)
        
        # Create sequences
        sequences = self._create_sequences(data_scaled)
        
        # Get reconstruction errors
        predictions = self.model.predict(sequences, verbose=0)
        mse = np.mean(np.power(sequences - predictions, 2), axis=(1, 2))
        
        # Detect anomalies
        sequence_anomalies = mse > self.threshold
        anomaly_mask = self._expand_anomalies(sequence_anomalies, len(data))
        
        if return_scores:
            # Map MSE scores to all points
            scores = np.zeros(len(data))
            for i, score in enumerate(mse):
                start_idx = i
                end_idx = min(i + self.sequence_length, len(data))
                scores[start_idx:end_idx] = np.maximum(
                    scores[start_idx:end_idx], 
                    score
                )
            return anomaly_mask, scores
        
        return anomaly_mask, None
    
    def predict_online(self, 
                      new_point: float,
                      history_buffer: np.ndarray) -> Tuple[bool, float, np.ndarray]:
        """
        Online anomaly detection for streaming data.
        
        Args:
            new_point: New data point
            history_buffer: Recent history (at least sequence_length points)
            
        Returns:
            is_anomaly: Whether new point is anomalous
            score: Anomaly score
            updated_buffer: Updated history buffer
        """
        if len(history_buffer) < self.sequence_length:
            raise ValueError(f"Buffer must contain at least {self.sequence_length} points")
        
        # Create sequence with new point
        sequence = np.append(history_buffer[-(self.sequence_length-1):], new_point)
        sequence = sequence.reshape(1, self.sequence_length, 1)
        
        # Normalize
        sequence_scaled = self.scaler.transform(sequence.reshape(-1, 1))
        sequence_scaled = sequence_scaled.reshape(1, self.sequence_length, 1)
        
        # Get reconstruction error
        prediction = self.model.predict(sequence_scaled, verbose=0)
        mse = np.mean(np.power(sequence_scaled - prediction, 2))
        
        is_anomaly = mse > self.threshold
        
        # Update buffer
        updated_buffer = np.append(history_buffer, new_point)
        
        return bool(is_anomaly), float(mse), updated_buffer
    
    def save(self, path: str):
        """Save model and configuration"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save(path / 'model.h5')
        
        # Save configuration
        config = {
            'sequence_length': self.sequence_length,
            'threshold_percentile': self.threshold_percentile,
            'architecture': self.architecture,
            'threshold': float(self.threshold) if self.threshold else None,
            'training_stats': self.training_stats
        }
        
        with open(path / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save scaler
        with open(path / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'TimeSeriesAnomalyDetector':
        """Load saved model"""
        path = Path(path)
        
        # Load configuration
        with open(path / 'config.json', 'r') as f:
            config = json.load(f)
        
        # Create instance
        detector = cls(
            sequence_length=config['sequence_length'],
            threshold_percentile=config['threshold_percentile'],
            architecture=config['architecture']
        )
        
        # Load model
        detector.model = tf.keras.models.load_model(path / 'model.h5')
        
        # Load scaler
        with open(path / 'scaler.pkl', 'rb') as f:
            detector.scaler = pickle.load(f)
        
        detector.threshold = config['threshold']
        detector.training_stats = config['training_stats']
        
        print(f"Model loaded from {path}")
        return detector

