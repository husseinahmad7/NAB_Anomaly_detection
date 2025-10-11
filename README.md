# Anomaly Detection in Time Series using LSTM Autoencoders

This notebook implements anomaly detection in time series data using a deep learning approach with LSTM (Long Short-Term Memory) autoencoders. It trains on the Numenta Anomaly Benchmark (NAB) dataset, specifically focusing on artificial data with known anomalies for evaluation.

## Project Overview

The notebook demonstrates:
- Data loading and preprocessing from the NAB dataset
- Building and training an LSTM autoencoder model
- Anomaly detection through reconstruction error thresholding
- Evaluation against ground truth anomaly labels
- Visualization of results and performance metrics

### Key Features
- **Bidirectional LSTM Autoencoder**: Uses stacked bidirectional LSTMs for robust sequence modeling
- **Sliding Window Sequences**: Creates overlapping sequences for training and prediction
- **Adaptive Thresholding**: Dynamically sets anomaly thresholds based on training data
- **NAB Ground Truth Evaluation**: Compares predictions against official anomaly windows
- **Comprehensive Visualization**: Plots time series, reconstruction errors, and training history

## Dependencies

Install the required packages using pip:

```bash
pip install numpy pandas matplotlib scikit-learn seaborn mlflow evidently torch torchvision tensorflow keras tqdm
```

### Key Libraries
- **TensorFlow/Keras**: For building and training the autoencoder model
- **NumPy/Pandas**: Data manipulation and preprocessing
- **Scikit-learn**: Metrics calculation
- **Matplotlib**: Visualization
- **Requests**: Downloading dataset files

## Dataset

The notebook uses the Numenta Anomaly Benchmark (NAB) dataset:
- **Training**: `art_daily_small_noise.csv` (no anomalies)
- **Testing**: `art_daily_jumpsup.csv` (contains artificial anomalies)

Downloads are handled automatically from: https://raw.githubusercontent.com/numenta/NAB/master/

## Usage

### Running in Jupyter Notebook

1. Open `anamoly_detection.ipynb` in Jupyter
2. Execute cells sequentially
3. The main function `main()` will:
   - Load and preprocess data
   - Train the LSTM autoencoder (50 epochs)
   - Predict and evaluate anomalies
   - Display visualizations

### Key Parameters
- `SEQUENCE_LENGTH = 100`: Window size for sequence creation
- `threshold_quantile = 99.9`: Percentile for anomaly threshold
- Can be adjusted in the `main()` function call

### Data Preprocessing
```python
# Normalization using training statistics
train_mean = train_df['value'].mean()
train_std = train_df['value'].std()
normalized = (data - train_mean) / train_std
```

## Model Architecture

### Encoder
- Multiple Bidirectional LSTM layers (64, 32, 16 units)
- RepeatVector for decoder input

### Decoder
- Bidirectional LSTM layers (16, 32, 64 units)
- TimeDistributed Dense layer for output

### Training
- Optimizer: Adam
- Loss: Mean Squared Error (MSE)
- Batch size: 32
- Validation split: 20%

## Evaluation

The notebook evaluates performance using:
- **Precision/Recall/F1-Score**: Binary classification metrics
- **Ground Truth Comparison**: Against NAB's official anomaly windows
- **Detection Rate**: Percentage of detected anomalies

### Example Results
```
=== ADAPTIVE METHOD ===
Threshold: 0.052105
Predicted anomalies: 408
Anomaly rate: 33.72%

=== NAB EVALUATION RESULTS ===
Ground truth anomalies: 403 points
Predicted anomalies: 408 points
Precision: 0.7377, Recall: 0.7469, F1: 0.7423
Anomaly window detected: True
```

## Visualizations

1. **Time Series Plot**: Shows data with predicted anomalies highlighted
2. **Reconstruction Error**: MSE across train/test data with threshold line
3. **Training History**: Loss curves for training/validation

## Files Structure

```
nab_data/
├── art_daily_small_noise.csv      # Training data
├── art_daily_jumpsup.csv         # Test data
└── combined_labels.json          # Ground truth labels
anamoly_detection.ipynb           # Main notebook
```
## Result

i found that this is the optimal:
```python
{
            'run_name': 'seq_150',
            'architecture': 'bidirectional',
            'sequence_length': 150,
            'epochs': 50,
            'batch_size': 32,
            'train_split': 0.7,
            'threshold_percentile': 99.5
        }
```

seq_150:
  Precision: 0.8645
  Recall: 0.8710
  F1: 0.8677

## References

- [NAB GitHub](https://github.com/numenta/NAB)
- [Deep Autoencoders for Time Series Anomaly Detection](https://www.tensorflow.org/tutorials/generative/autoencoder)
- TensorFlow/Keras Documentation

## License

This project uses the NAB dataset which is released under the MIT License.
