
Folder highlights
Code defines Agent classes for fraud analysis, including FeatureAgent, LLM-based agents like CoordinatorAgent, and a ReportAgent.

# File: agents/tool_agents.py
import pandas as pd
import numpy as np
import os
from agents.base_agent import BaseAgent

# Define paths
DATA_PATH = './data'
TRAIN_SAMPLE_PATH = f'{DATA_PATH}/train_sample.parquet'
TEST_SAMPLE_PATH = f'{DATA_PATH}/balanced_data_shuffled.parquet'


class FeatureAgent(BaseAgent):
    """
    Tool-based agent responsible for all data operations.
    It loads, caches, and analyzes data on demand from the filesystem.
    """

    def __init__(self, recorder):
        super().__init__("FA", "FeatureAgent", "Tool-based", recorder)
        self.df_train_sample = None
        self.df_test_sample = None
        self.log("Initialized. Ready to load data.")

    def cache_reference_data(self):
        """
        Loads the pre-processed Parquet samples into memory.
        This is the "Step 1" of the MAS orchestration.
        """
        self.log(f"Loading reference data from {DATA_PATH}...")
        try:
            self.df_train_sample = pd.read_parquet(TRAIN_SAMPLE_PATH)
            self.df_test_sample = pd.read_parquet(TEST_SAMPLE_PATH)

            # --- FIX: Ensure index is named (even if just the default index) ---
            self.df_train_sample.index.name = 'OriginalIndex'
            self.df_test_sample.index.name = 'OriginalIndex'

            self.log(
                f"Loaded train_sample ({len(self.df_train_sample)} rows) and test_sample ({len(self.df_test_sample)} rows).")

        except FileNotFoundError:
            self.log(f"Error: Parquet files not found at {TRAIN_SAMPLE_PATH} or {TEST_SAMPLE_PATH}.")
            self.log("Please run 'python preprocess.py' first to generate the sample files.")
            # Re-raise the error to stop the orchestration
            raise

    # --- FIX: Entire function rewritten to match new data ---
    def get_transaction_analysis(self, transaction_id):
        """
        Analyzes a single transaction ID/Index (based on new data) and builds the "Evidence Package".
        """
        self.log(f"Received request to analyze Transaction Index/ID: {transaction_id}")

        if self.df_train_sample is None or self.df_test_sample is None:
            self.log("Error: Reference data not cached. Caching now...")
            self.cache_reference_data()

        try:
            # 1. Get Target Transaction
            try:
                # transaction_id is now the index label from the .parquet file
                target_tx = self.df_test_sample.loc[transaction_id].to_dict()
            except KeyError:
                self.log(f"KeyError: Index {transaction_id} not found in test_sample data.")
                raise KeyError(f"Index {transaction_id} not found in test_sample.parquet.")

            # 2. Get Contextual Evidence (--- This is the core logic that was rewritten ---)
            contextual_evidence = {}

            # Check for key columns in the new data
            required_cols_test = ['customer', 'merchant', 'amount', 'category', 'fraud']
            for col in required_cols_test:
                if col not in self.df_test_sample.columns:
                    raise KeyError(
                        f"Missing required column in test_sample.parquet: '{col}'. Please re-run preprocess.py.")

            required_cols_train = ['customer', 'merchant', 'amount', 'category', 'fraud']
            for col in required_cols_train:
                if col not in self.df_train_sample.columns:
                    raise KeyError(
                        f"Missing required column in train_sample.parquet: '{col}'. Please re-run preprocess.py.")

            # --- Safely extract data ---
            customer_val = target_tx.get('customer')
            merchant_val = target_tx.get('merchant')

            if pd.notna(customer_val):
                # Get historical data for this customer
                customer_history = self.df_train_sample[self.df_train_sample['customer'] == customer_val]
                if not customer_history.empty:
                    # --- FIX: Generate new evidence ---
                    #contextual_evidence['avg_transaction_amt_for_customer'] = round(customer_history['amount'].mean(), 2)
                    amt = pd.to_numeric(customer_history["amount"], errors="coerce").astype("float64")
                    amt = amt[np.isfinite(amt)] 
                    contextual_evidence["avg_transaction_amt_for_customer"] = round(float(amt.mean()), 2) if len(amt) else 0.0

                    contextual_evidence['total_past_transactions_for_customer'] = len(customer_history)
                    contextual_evidence['past_fraud_count_for_customer'] = int(customer_history['fraud'].sum())
                    contextual_evidence['most_frequent_category_for_customer'] = customer_history['category'].mode().iloc[0] if not customer_history['category'].mode().empty else 'N/A'
                else:
                    contextual_evidence['avg_transaction_amt_for_customer'] = 'N/A (New Customer)'
                    contextual_evidence['total_past_transactions_for_customer'] = 0
                    contextual_evidence['past_fraud_count_for_customer'] = 0


            if pd.notna(merchant_val):
                # Get historical data for this merchant
                merchant_history = self.df_train_sample[self.df_train_sample['merchant'] == merchant_val]
                if not merchant_history.empty:
                    # Check if this customer is new to this merchant
                    is_new_for_merchant = customer_val not in merchant_history['customer'].unique()
                    contextual_evidence['is_new_customer_for_merchant'] = is_new_for_merchant
                    contextual_evidence['total_transactions_at_merchant'] = len(merchant_history)
                    #contextual_evidence['fraud_rate_at_merchant'] = round(merchant_history['fraud'].mean(), 3)
                    fr = pd.to_numeric(merchant_history["fraud"], errors="coerce").astype("float64")
                    fr = fr[np.isfinite(fr)]
                    contextual_evidence["fraud_rate_at_merchant"] = round(float(fr.mean()), 3) if len(fr) else 0.0

                else:
                    contextual_evidence['is_new_customer_for_merchant'] = True
                    contextual_evidence['total_transactions_at_merchant'] = 0
                    contextual_evidence['fraud_rate_at_merchant'] = 'N/A (New Merchant)'


            # 3. Assemble the final package
            evidence_package = {
                "target_transaction": target_tx,
                "contextual_evidence": contextual_evidence
            }

            return evidence_package

        except KeyError as e:
            self.log(f"Data analysis failed due to a missing key: {e}")
            raise e
        except Exception as e:
            self.log(f"An unexpected error occurred during analysis: {e}")
            raise e

