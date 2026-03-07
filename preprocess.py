# File: preprocess.py
import pandas as pd
import numpy as np
import os

# --- Configuration ---
DATA_PATH = './data'
# The original large file path 
TRANS_PATH = f'{DATA_PATH}/bs140513_032310.csv'

# output path
TRAIN_PARQUET = f'{DATA_PATH}/train_sample.parquet'  # For LLM training (balanced ratio)
TEST_PARQUET = f'{DATA_PATH}/test_sample.parquet'  # For final inspection (true proportion)

# For final inspection
CATEGORICAL_FEATURES = [
    'age', 'gender', 'zipcodeOri', 'merchant', 'zipMerchant', 'category',
]


def reduce_mem_usage(df):
    """Auxiliary functions for reducing memory usage"""
    start_mem = df.memory_usage().sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and col_type.name != 'category':
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type.name != 'category':
            if df[col].nunique() / len(df[col]) < 0.5:
                df[col] = df[col].astype('category')
    end_mem = df.memory_usage().sum() / 1024 ** 2
    print(f'Memory reduced: {start_mem:.2f} MB -> {end_mem:.2f} MB')
    return df


def main():
    print(">>> Step 1: Loading raw data...")
    if not os.path.exists(TRANS_PATH):
        print(f"Error: {TRANS_PATH} not found.")
        return

    df = pd.read_csv(TRANS_PATH)

    # Simple column type processing
    for col in df.columns:
        if col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype('object')

    df = reduce_mem_usage(df)

    # Divide the Test Set (true ratio) and the Train Set (balanced ratio)
    print("\n>>> Step 2: Splitting Datasets...")

    df_fraud = df[df['fraud'] == 1]
    df_normal = df[df['fraud'] == 0]

    print(f"   Total Fraud: {len(df_fraud)}")
    print(f"   Total Normal: {len(df_normal)}")

    # A. Build the Test Set - Maintain a real fraud rate of 1.2%
    # Objective: 1,000 frauds, matching approximately 82,000 normal samples at a ratio of 1:82
    TEST_FRAUD_COUNT = 1000
    if len(df_fraud) < TEST_FRAUD_COUNT:
        print("Warning: Not enough fraud samples for test set, using 20%.")
        TEST_FRAUD_COUNT = int(len(df_fraud) * 0.2)

    TEST_NORMAL_COUNT = int(TEST_FRAUD_COUNT * 82)  # 1.2% fraud rate

    test_fraud = df_fraud.sample(n=TEST_FRAUD_COUNT, random_state=42)
    test_normal = df_normal.sample(n=TEST_NORMAL_COUNT, random_state=42)

    df_test = pd.concat([test_fraud, test_normal]).sample(frac=1, random_state=42)

    # B. Prepare the training pool (eliminate the data that has already been selected into the test set)
    train_fraud_pool = df_fraud.drop(test_fraud.index)
    train_normal_pool = df_normal.drop(test_normal.index)

    # C. Build the training Set - target ratio 1:3 (Fraud:Normal)
    # Utilize all the remaining fraud samples
    sft_fraud = train_fraud_pool.copy()

    # SFT_NORMAL_COUNT = len(sft_fraud) * 3
    SFT_NORMAL_COUNT = len(sft_fraud) * 1

    # Sample from the remaining normal sample pool
    sft_normal = train_normal_pool.sample(n=SFT_NORMAL_COUNT, random_state=42)

    df_train = pd.concat([sft_fraud, sft_normal]).sample(frac=1, random_state=42)

    print(f"\n>>> Step 3: Saving Parquet Files...")

    # Save the test set (for main.py/batch_predict.py)
    df_test.to_parquet(TEST_PARQUET, index=True)
    print(f"   [TEST SET] Saved to {TEST_PARQUET}")
    print(f"   - Shape: {df_test.shape}")
    print(f"   - Fraud Rate: {df_test['fraud'].mean():.4%} (Should be approx 1.2%)")

    # Save the training set (for build_sft_dataset.py)
    df_train.to_parquet(TRAIN_PARQUET, index=True)
    print(f"   [TRAIN SET] Saved to {TRAIN_PARQUET}")
    print(f"   - Shape: {df_train.shape}")
    print(f"   - Fraud Rate: {df_train['fraud'].mean():.4%} (Should be approx 25%)")

    print("\nPre-processing complete. Now run 'build_sft_dataset.py'.")


if __name__ == "__main__":
    main()

