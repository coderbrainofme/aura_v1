"""
Script to prepare the dataset for Brain Advisor training.

This script loads the combined Pass 2 alpha-mined dataset, performs
feature engineering (flattening nested dictionaries and arrays), defines
training targets, and creates time-based train/validation splits.
"""
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from aura.core.types import TradeSnapshot
from aura.core.enums import Side, Timeframe

# --- Configuration ---
INPUT_BASE_DIR = "data/processed"
OUTPUT_BASE_DIR = "data/training"
SYMBOL = "XAUUSD" # Example symbol, will be passed as argument
TIMEFRAME = "M15" # Example timeframe, will be passed as argument

def prepare_data_for_training(symbol: str, timeframe_str: str):
    """
    Loads the combined dataset, engineers features, defines targets,
    and creates time-based train/validation splits.
    """
    try:
        timeframe_enum = Timeframe[timeframe_str.upper()]
    except KeyError:
        print(f"Error: Invalid timeframe '{timeframe_str}'. Must be one of {list(Timeframe.__members__.keys())}")
        return

    input_path = os.path.join(INPUT_BASE_DIR, symbol, f"pass_2_alpha_mined_log_{timeframe_enum.name}.csv")
    output_dir = os.path.join(OUTPUT_BASE_DIR, symbol, timeframe_enum.name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"--- Preparing Training Data for {symbol} {timeframe_enum.name} ---")
    print(f"Loading data from {input_path}...")

    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}. Please run Pass 2 first.")
        return

    df = pd.read_csv(input_path)

    if df.empty:
        print("Loaded DataFrame is empty. No data to prepare. Exiting.")
        return

    # Convert relevant columns from string representation of dict/list back to actual objects
    df['cnn_embedding'] = df['cnn_embedding'].apply(eval).apply(np.array)
    df['decoder_features'] = df['decoder_features'].apply(eval)
    df['news_features'] = df['news_features'].apply(eval)

    # --- Feature Engineering (Flattening) ---
    print("Performing feature engineering...")

    # Flatten decoder_features
    decoder_features_df = pd.json_normalize(df['decoder_features'])
    decoder_features_df.columns = [f"decoder.{col}" for col in decoder_features_df.columns]

    # Flatten news_features
    news_features_df = pd.json_normalize(df['news_features'])
    news_features_df.columns = [f"news.{col}" for col in news_features_df.columns]

    # Combine all numeric features
    # Exclude original nested columns and non-numeric columns
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    base_features_df = df[numeric_cols + ['r_multiple', 'outcome', 'fixed_r_multiple', 'fixed_outcome']].copy()
    
    # Drop columns that are targets or will be replaced by flattened versions
    base_features_df = base_features_df.drop(columns=['r_multiple', 'outcome', 'fixed_r_multiple', 'fixed_outcome'], errors='ignore')

    # Combine CNN embedding (already np.array, will be handled by model input layer)
    cnn_embedding_df = pd.DataFrame(df['cnn_embedding'].tolist(), index=df.index)
    cnn_embedding_df.columns = [f'cnn_embed_{i}' for i in range(cnn_embedding_df.shape[1])]

    # Final feature set (X)
    X = pd.concat([base_features_df, decoder_features_df, news_features_df, cnn_embedding_df], axis=1)
    
    # Handle potential non-numeric columns introduced by flattening (e.g., 'news.next_event_impact')
    X = X.select_dtypes(include=np.number)
    X = X.fillna(0) # Fill NaNs, a simple strategy for now

    # --- Define Targets (y) ---
    print("Defining training targets...")

    # Target 1: p_win (binary classification: 1 if r_multiple > 0, 0 otherwise)
    y_p_win = (df['r_multiple'] > 0).astype(int)

    # Target 2: expected_R (regression: r_multiple)
    y_expected_R = df['r_multiple']

    # Target 3: action_suggestion (multi-class classification)
    # 'take_as_is' for original winners or trades with no fix
    # 'modify_direction' for fixed_type='direction_change'
    # 'skip_news' for fixed_type='skip_news_event'
    y_action_suggestion = pd.Series('take_as_is', index=df.index)
    y_action_suggestion.loc[df['fix_type'] == 'direction_change'] = 'modify_direction'
    y_action_suggestion.loc[df['fix_type'] == 'skip_news_event'] = 'skip_news'
    # If original was a loser and no fix was found, maybe 'avoid_original_loser'
    y_action_suggestion.loc[(df['outcome'] == -1) & (df['fix_type'].isnull())] = 'avoid_original_loser'


    # --- Time-Based Train/Validation Split ---
    print("Creating time-based train/validation split...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by='timestamp')

    # Simple 80/20 time-based split
    split_point = int(len(df) * 0.8)
    X_train, X_val = X.iloc[:split_point], X.iloc[split_point:]
    y_p_win_train, y_p_win_val = y_p_win.iloc[:split_point], y_p_win.iloc[split_point:]
    y_expected_R_train, y_expected_R_val = y_expected_R.iloc[:split_point], y_expected_R.iloc[split_point:]
    y_action_suggestion_train, y_action_suggestion_val = y_action_suggestion.iloc[:split_point], y_action_suggestion.iloc[split_point:]

    # Save processed data
    print(f"Saving processed data to {output_dir}...")
    X_train.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
    X_val.to_csv(os.path.join(output_dir, "X_val.csv"), index=False)
    y_p_win_train.to_csv(os.path.join(output_dir, "y_p_win_train.csv"), index=False)
    y_p_win_val.to_csv(os.path.join(output_dir, "y_p_win_val.csv"), index=False)
    y_expected_R_train.to_csv(os.path.join(output_dir, "y_expected_R_train.csv"), index=False)
    y_expected_R_val.to_csv(os.path.join(output_dir, "y_expected_R_val.csv"), index=False)
    y_action_suggestion_train.to_csv(os.path.join(output_dir, "y_action_suggestion_train.csv"), index=False)
    y_action_suggestion_val.to_csv(os.path.join(output_dir, "y_action_suggestion_val.csv"), index=False)

    print(f"--- Training Data Preparation Finished for {symbol} {timeframe_enum.name} ---")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare training data for Brain Advisor.")
    parser.add_argument("--symbol", type=str, required=True, help="The trading symbol (e.g., XAUUSD).")
    parser.add_argument("--timeframe", type=str, required=True, help="The timeframe (e.g., M15, H1).")
    args = parser.parse_args()
    prepare_data_for_training(args.symbol.upper(), args.timeframe.upper())
