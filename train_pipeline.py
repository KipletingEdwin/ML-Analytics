
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(file_path):
    print("Loading historical telemetry dataset...")
    df = pd.read_csv(file_path)
    
    # FIX: Strip any accidental whitespace or hidden formatting from column names
    df.columns = df.columns.str.strip()
    
    # DOUBLE FIX: If the columns are still messed up, force-override them to match your structure
    expected_cols = ["timestamp", "asset_id", "vibration", "temperature", "current", "state_label"]
    if len(df.columns) == len(expected_cols):
        df.columns = expected_cols

    print(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns.")
    
    # Transform raw text timestamps into numeric datetime objects
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Sort structurally by asset name/ID and then chronologically
    df = df.sort_values(by=['asset_id', 'timestamp']).reset_index(drop=True)
    print("Data successfully ingested and sorted chronologically by asset.")
    
    return df



# Insert this function right below your load_data function

def engineer_features(df):
    print("⚙️ Engineering time-series rolling features and trends...")
    
    # 1. Group rows by asset_id so separate baggage conveyor metrics do not mix together
    asset_groups = df.groupby('asset_id')
    
    # 2. Rolling Means: Calculates average over the last 2 seconds (8 ticks) to track baseline drift
    df['vibration_roll_mean'] = asset_groups['vibration'].transform(lambda x: x.rolling(8, min_periods=1).mean())
    df['temperature_roll_mean'] = asset_groups['temperature'].transform(lambda x: x.rolling(8, min_periods=1).mean())
    df['current_roll_mean'] = asset_groups['current'].transform(lambda x: x.rolling(8, min_periods=1).mean())
    
    # 3. Rolling Standard Deviation: Measures sensor instability (rattling/vibrational friction)
    df['vibration_roll_std'] = asset_groups['vibration'].transform(lambda x: x.rolling(8, min_periods=1).std().fillna(0))
    df['current_roll_std'] = asset_groups['current'].transform(lambda x: x.rolling(8, min_periods=1).std().fillna(0))
    
    # 4. Thermal Velocity: Tracks temperature difference between the current tick and the prior tick
    df['temp_velocity'] = asset_groups['temperature'].diff().fillna(0)
    
    print("✅ Feature engineering complete. Added rolling statistics and velocity vectors.")
    return df


# Insert this function right below your engineer_features function

# Open train_pipeline.py and find the prepare_and_split_data function:

def prepare_and_split_data(df):
    print("🔢 Encoding text labels and splitting dataset...")
    
    # CRITICAL FIX: Removed raw 'vibration', 'temperature', and 'current'
    # The model is now blind to raw thresholds and must learn dynamic behaviors
    feature_cols = [
        'vibration_roll_mean', 
        'temperature_roll_mean', 
        'current_roll_mean',
        'vibration_roll_std', 
        'current_roll_std', 
        'temp_velocity'
    ]
    
    X = df[feature_cols]
    
    # Label encoding stays exactly the same
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['state_label'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.3, 
        random_state=42, 
        stratify=y
    )
    
    print(f"📊 Training Matrix Size: {X_train.shape} samples.")
    print(f"🧪 Testing Matrix Size: {X_test.shape} samples.")
    
    return X_train, X_test, y_train, y_test, label_encoder



# Insert this function right below your prepare_and_split_data function

def train_model(X_train, y_train):
    print("⚖️ Calculating cost-sensitive weights to balance dataset classes...")
    # Computes weights inversely proportional to class frequencies
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    
    print("🏋️ Initialising and training XGBoost Multi-Class Classifier...")
    # Instantiate the algorithm with regularised bounds
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        max_depth=5,            # Limits tree depth to prevent overfitting on simulation noise
        learning_rate=0.1,      # Step size shrinkage used to prevent overfitting
        n_estimators=100,       # Total number of sequential trees to grow
        random_state=42,
        eval_metric='mlogloss'  # Evaluates multi-class log loss criteria
    )
    
    # Train the boosting array with your corrective weights
    model.fit(X_train, y_train, sample_weight=sample_weights)
    print("✅ Model training process complete.")
    
    return model


import matplotlib.pyplot as plt
import seaborn as sns

# Insert this function right below your train_model function

def evaluate_model(model, X_test, y_test, label_encoder):
    print("\n📊 --- GENERATING MODEL PERFORMANCE METRICS ---")
    
    # 1. Run predictions on our held-out testing dataset
    y_pred = model.predict(X_test)
    
    # 2. Decode integer values back to human-readable strings
    y_test_decoded = label_encoder.inverse_transform(y_test)
    y_pred_decoded = label_encoder.inverse_transform(y_pred)
    
    # 3. Print the standard Classification Report (Precision, Recall, F1)
    print("\n📋 Classification Report:")
    print(classification_report(y_test_decoded, y_pred_decoded))
    
    # 4. Extract and print feature importance scores
    importances = pd.DataFrame({
        'Feature': X_test.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    print("\n💡 Feature Importance Rankings:")
    print(importances.to_string(index=False))
    
    # 5. Visual Evaluation: Generate and save Confusion Matrix Heatmap
    print("\n🖼️ Plotting Confusion Matrix graphic...")
    labels_order = ["Normal", "Degradation", "Failure"]
    cm = confusion_matrix(y_test_decoded, y_pred_decoded, labels=labels_order)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels_order, yticklabels=labels_order
    )
    plt.title('BHS Predictive Maintenance Confusion Matrix')
    plt.ylabel('Actual Condition (Ground Truth)')
    plt.xlabel('XGBoost Predicted Condition')
    plt.tight_layout()
    
    # Save chart as image for easy copying directly into your thesis report document
    plt.savefig('bhs_confusion_matrix.png', dpi=300)
    print("✅ Confusion Matrix graphic saved to disk as 'bhs_confusion_matrix.png'")


# Finally, complete the full run_pipeline loop execution sequence:

def run_pipeline():
    print("🚀 Starting BHS Offline Predictive Maintenance Pipeline...")
    DATA_PATH = "data/bhs_telemetry.csv"
    
    try:
        df = load_data(DATA_PATH)
        df = engineer_features(df)
        X_train, X_test, y_train, y_test, label_encoder = prepare_and_split_data(df)
        
        # Train
        model = train_model(X_train, y_train)
        joblib.dump(model, 'bhs_xgboost_model.pkl')
        
        # Evaluate performance and export charts
        evaluate_model(model, X_test, y_test, label_encoder)
        print("\n🎉 Offline Training Pipeline Completed Successfully!")
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find your data file at {DATA_PATH}.")


if __name__ == "__main__":
    run_pipeline()
