"""
Script to train the Brain Advisor model.

This script loads the prepared training and validation datasets, defines
and trains a simple neural network model, and saves the trained model.
"""
import pandas as pd
import numpy as np
import os
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from aura.core.enums import Side # Not directly used here, but good to have for context

# --- Configuration ---
TRAINING_DATA_BASE_DIR = "data/training"
MODELS_DIR = "models"
SYMBOL = "XAUUSD" # Example symbol, will be passed as argument
TIMEFRAME = "M15" # Example timeframe, will be passed as argument

def train_brain_advisor(symbol: str, timeframe: str):
    """
    Loads prepared data, trains a simple neural network, and saves the model.
    """
    input_dir = os.path.join(TRAINING_DATA_BASE_DIR, symbol, timeframe)
    model_output_dir = os.path.join(MODELS_DIR, symbol, timeframe)
    os.makedirs(model_output_dir, exist_ok=True)

    print(f"--- Training Brain Advisor for {symbol} {timeframe} ---")
    print(f"Loading data from {input_dir}...")

    # Load datasets
    try:
        X_train = pd.read_csv(os.path.join(input_dir, "X_train.csv"))
        X_val = pd.read_csv(os.path.join(input_dir, "X_val.csv"))
        y_p_win_train = pd.read_csv(os.path.join(input_dir, "y_p_win_train.csv")).squeeze()
        y_p_win_val = pd.read_csv(os.path.join(input_dir, "y_p_win_val.csv")).squeeze()
        # y_expected_R_train = pd.read_csv(os.path.join(input_dir, "y_expected_R_train.csv")).squeeze()
        # y_expected_R_val = pd.read_csv(os.path.join(input_dir, "y_expected_R_val.csv")).squeeze()
        # y_action_suggestion_train = pd.read_csv(os.path.join(input_dir, "y_action_suggestion_train.csv")).squeeze()
        # y_action_suggestion_val = pd.read_csv(os.path.join(input_dir, "y_action_suggestion_val.csv")).squeeze()
    except FileNotFoundError:
        print(f"Error: Training data not found in {input_dir}. Please run prepare_training_data.py first.")
        return

    if X_train.empty:
        print("Training data is empty. Exiting.")
        return

    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Define a simple neural network model for p_win
    print("Defining neural network model...")
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid') # Binary classification for p_win
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Train the model
    print("Training model...")
    history = model.fit(
        X_train_scaled, y_p_win_train,
        epochs=10,
        batch_size=32,
        validation_data=(X_val_scaled, y_p_win_val),
        verbose=1
    )

    # Save the trained model
    model_path = os.path.join(model_output_dir, "brain_advisor_p_win_model.h5")
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Optionally, save the scaler
    import joblib
    scaler_path = os.path.join(model_output_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

    print(f"--- Brain Advisor Training Finished for {symbol} {timeframe} ---")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the Brain Advisor model.")
    parser.add_argument("--symbol", type=str, required=True, help="The trading symbol (e.g., XAUUSD).")
    parser.add_argument("--timeframe", type=str, required=True, help="The timeframe (e.g., M15, H1).")
    args = parser.parse_args()
    train_brain_advisor(args.symbol.upper(), args.timeframe.upper())
