from pipeline import AnomalyDetectionPipeline
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================================
# USAGE
# ============================================================================

def training():
    """Example: Train a new model"""
    print("="*70)
    print("EXAMPLE 1: Training a new model")
    print("="*70)
    
    # Load data
    df = pd.read_csv('nab_data/art_daily_jumpsup.csv', 
                     parse_dates=['timestamp'], 
                     index_col='timestamp')
    
    # Split data (70% train, 30% test)
    split_point = int(len(df) * 0.7)
    train_df = df.iloc[:split_point]
    test_df = df.iloc[split_point:]
    
    # Initialize pipeline
    pipeline = AnomalyDetectionPipeline(model_path='models/production_model')
    
    # Train model
    print("\nTraining model...")
    history = pipeline.train(
        train_df,
        sequence_length=100,
        threshold_percentile=99.9,
        architecture='bidirectional',
        epochs=50,
        verbose=1
    )
    
    print("\n✓ Model trained and saved")
    print(f"  Final loss: {history['loss'][-1]:.6f}")
    print(f"  Final val_loss: {history['val_loss'][-1]:.6f}")
    
    return pipeline


def inference():
    """Example: Use trained model for inference"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Batch inference on new data")
    print("="*70)
    
    # Load test data
    df = pd.read_csv('nab_data/art_daily_jumpsup.csv',
                     parse_dates=['timestamp'],
                     index_col='timestamp')
    test_df = df.iloc[int(len(df) * 0.7):]
    
    # Load pipeline
    pipeline = AnomalyDetectionPipeline(model_path='models/production_model')
    
    # Detect anomalies
    print("\nDetecting anomalies...")
    results = pipeline.detect_batch(test_df)
    
    # Generate report
    report = pipeline.generate_report(results, 'anomaly_report.json')
    
    print(f"\n✓ Analysis complete")
    print(f"  Total points: {report['summary']['total_points']}")
    print(f"  Anomalies: {report['summary']['anomalies_detected']}")
    print(f"  Anomaly rate: {report['summary']['anomaly_rate']:.2%}")
    
    # Visualize
    fig, axes = plt.subplots(2, 1, figsize=(15, 8))
    
    axes[0].plot(results.index, results['value'], alpha=0.7, linewidth=0.5)
    anomaly_times = results[results['is_anomaly']].index
    axes[0].scatter(anomaly_times, results.loc[anomaly_times]['value'],
                   color='red', s=20, alpha=0.6, label='Anomalies')
    axes[0].set_title('Time Series with Detected Anomalies')
    axes[0].legend()
    
    axes[1].plot(results.index, results['anomaly_score'], alpha=0.7)
    axes[1].axhline(results['threshold'].iloc[0], color='red', 
                   linestyle='--', label='Threshold')
    axes[1].set_title('Anomaly Scores')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('anomaly_detection_results.png', dpi=150)
    print("\n✓ Visualization saved: anomaly_detection_results.png")
    
    return results, report


def streaming():
    """Example: Real-time monitoring"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Real-time stream monitoring")
    print("="*70)
    
    # Load data (simulate streaming)
    df = pd.read_csv('nab_data/art_daily_jumpsup.csv',
                     parse_dates=['timestamp'],
                     index_col='timestamp')
    
    # Alert callback
    def alert_handler(alert):
        severity_emoji = "🔴" if alert['severity'] == 'high' else "🟡"
        print(f"{severity_emoji} ALERT: {alert['timestamp']} - "
              f"Score: {alert['score']:.4f} ({alert['severity']})")
    
    # Monitor stream
    pipeline = AnomalyDetectionPipeline(model_path='models/production_model')
    
    print("\nMonitoring stream...")
    alerts = pipeline.monitor_stream(
        df,
        alert_callback=alert_handler
    )
    
    print(f"\n✓ Monitoring complete")
    print(f"  Total alerts: {len(alerts)}")
    print(f"  High severity: {sum(1 for a in alerts if a['severity'] == 'high')}")
    print(f"  Medium severity: {sum(1 for a in alerts if a['severity'] == 'medium')}")
    
    return alerts


if __name__ == "__main__":
    print("\n")
    print("╔" + "═"*68 + "╗")
    print("║" + " "*10 + "PRODUCTION ANOMALY DETECTION SYSTEM" + " "*23 + "║")
    print("╚" + "═"*68 + "╝")
    print("\n")
    
    # Run examples
    pipeline = training()
    results, report = inference()
    alerts = streaming()
    
    print("\n" + "="*70)
    print("ALL EXAMPLES COMPLETE")
    print("="*70)
    print("\nGenerated files:")
    print("  - models/production_model/      (Saved model)")
    print("  - anomaly_report.json           (Analysis report)")
    print("  - anomaly_detection_results.png (Visualization)")
