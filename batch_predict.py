# File: batch_predict.py
import os
import re
import logging
import json
import pandas as pd
from llama_cpp import Llama
from main import run_mas_orchestration
from agents.tool_agents import TEST_SAMPLE_PATH
from tqdm import tqdm

# --- 1. Configuration ---

# Define the names of the two models
ANALYST_MODEL_FILE = "qwen2.5-1.5b-q4_k_m_analyst.gguf"  
SKEPTIC_MODEL_FILE = "qwen2.5-1.5b-q4_k_m_skeptic.gguf"  


#ANALYST_MODEL_FILE = "meta-llama-3-8b-instruct.Q5_K_M.gguf" 
#SKEPTIC_MODEL_FILE = "meta-llama-3-8b-instruct.Q5_K_M.gguf"


ANALYST_MODEL_PATH = f"./models/{ANALYST_MODEL_FILE}"
SKEPTIC_MODEL_PATH = f"./models/{SKEPTIC_MODEL_FILE}"

# Set the number of transactions
TRANSACTIONS_TO_TEST = 200

# Output filename
OUTPUT_CSV_FILE = "batch_prediction_results_with_dialogue.csv"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def format_dialogue_to_text(dialogue) -> str:
    """
    Convert recorder.dialogue to a human-readable text format.
    It contains the message content of [timestamp: ID: Name: Role]
    """
    if dialogue is None:
        return ""

    if isinstance(dialogue, str):
        return dialogue.strip()

    # Handle the situation of nested dictionaries
    if isinstance(dialogue, dict):
        for k in ("dialogue", "dialogue_log", "logs", "history"):
            if k in dialogue and isinstance(dialogue[k], list):
                dialogue = dialogue[k]
                break
        else:
            return str(dialogue)

    # Format list
    if isinstance(dialogue, list):
        lines = []
        for item in dialogue:
            if isinstance(item, dict):
                ts = item.get("timestamp") or item.get("time") or item.get("ts") or ""
                # Remove role confusion and clearly distinguish between ID and Role
                agent = item.get("agent") or item.get("agent_id") or item.get("speaker") or ""
                name = item.get("name") or item.get("agent_name") or ""
                # Get the Role
                level = item.get("role") or item.get("level") or item.get("type") or item.get("tag") or ""
                msg = item.get("message") or item.get("content") or item.get("text") or ""

                header_parts = []
                if ts: header_parts.append(str(ts))
                if agent: header_parts.append(str(agent))
                if name and str(name) not in str(agent): header_parts.append(str(name))
                if level: header_parts.append(str(level))

                # Format: [0.02s: CA: CoordinatorAgent: Task]
                header = "[" + " | ".join(header_parts) + "]" if header_parts else "[LOG]"
                lines.append(f"{header} {str(msg).strip()}")
            else:
                lines.append(str(item).strip())

        return "\n".join([l for l in lines if l])

    return str(dialogue).strip()


# --- 2. GGUF Model Loading ---

def load_local_model(model_path):
    if not os.path.exists(model_path):
        logger.warning(f"--- Model file not found at {model_path} ---")
        return None

    try:
        logger.info(f"--- Loading local GGUF model: {model_path} ---")
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=35,
            main_gpu=0,
            use_mmap=False,
            n_ctx=4096,
            verbose=True
        )
        logger.info("--- Local GGUF model loaded successfully ---")
        return llm
    except Exception as e:
        logger.error(f"--- Failed to load GGUF model: {e} ---", exc_info=True)
        return None


# --- 3. Result Parsing Helper Functions ---

def parse_decision_to_binary(decision_text):
    if not decision_text:
        return 0

    # === 1. Highest priority: XML mandatory tags ===
    tag_match = re.search(r"<DECISION>\s*(FRAUD|LEGITIMATE)\s*</DECISION>", decision_text, re.IGNORECASE)
    if tag_match:
        val = tag_match.group(1).upper()
        return 1 if val == "FRAUD" else 0

    # === 2. Second-highest priority: DECISION: Keyword matching ===
    # "DECISION: Low Risk", "DECISION: Possible Fraud" 
    dec_match = re.search(r"DECISION:\s*([^\n]+)", decision_text, re.IGNORECASE)
    if dec_match:
        val = dec_match.group(1).lower()
        if re.search(r"(fraud|high\s*risk|medium\s*risk)", val): 
            return 1
        if re.search(r"(legitimate|low\s*risk|normal|clean)", val):
            return 0

    # === 3. Sentence-level semantic analysis (skip conditional sentences) ===
    # Split the text by periods or line breaks
    sentences = re.split(r'[.\n]', decision_text)
    
    # Start looking forward from the last sentence (because the conclusion is usually at the end)
    for sent in reversed(sentences):
        sent = sent.strip().lower()
        if not sent: 
            continue
            
        # if this sentence contains "if "(if), skip it directly to prevent being misled by the model's recitation rules
        if "if " in sent and "fraud" in sent:
            continue
        
        # Check high-risk words
        if re.search(r"\b(fraud|high risk|medium risk)\b", sent):
            return 1
        # Check low-risk vocabulary
        if re.search(r"\b(legitimate|low risk|not fraud|clean)\b", sent):
            return 0

    # If all methods are exhausted and it still cannot be found, 0 is returned by default
    return 0


# --- 4. Main Batch Evaluation Function ---

def run_batch_evaluation():
    logger.info("--- Batch evaluation started ---")

    # Load the two models respectively
    logger.info(f"Loading Analyst Model from {ANALYST_MODEL_PATH}...")
    analyst_llm = load_local_model(ANALYST_MODEL_PATH)

    logger.info(f"Loading Skeptic Model from {SKEPTIC_MODEL_PATH}...")
    skeptic_llm = load_local_model(SKEPTIC_MODEL_PATH)

    if not analyst_llm or not skeptic_llm:
        logger.error("One or both models failed to load. Aborting.")
        return

    # === Load the data file ===
    logger.info(f"Loading dataset from {TEST_SAMPLE_PATH}...")
    try:
        if str(TEST_SAMPLE_PATH).endswith('.parquet'):
            df_full = pd.read_parquet(TEST_SAMPLE_PATH)
        else:
            df_full = pd.read_csv(TEST_SAMPLE_PATH)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return
    
    # sampling
    # 1. Separate black and white samples
    df_fraud = df_full[df_full['fraud'] == 1]
    df_normal = df_full[df_full['fraud'] == 0]
    
    logger.info(f"Dataset stats - Fraud: {len(df_fraud)}, Normal: {len(df_normal)}")

    # 2. Separate black and white samples
    target_total = TRANSACTIONS_TO_TEST
    n_fraud = min(len(df_fraud), target_total // 2)
    n_normal = target_total - n_fraud
    
    # 3. random sampling
    sample_fraud = df_fraud.sample(n=n_fraud, random_state=42) 
    sample_normal = df_normal.sample(n=n_normal, random_state=42)
    
    # 4. Merge and reshuffle
    df_test = pd.concat([sample_fraud, sample_normal]).sample(frac=1, random_state=42)
    
    num_to_run = len(df_test)
    logger.info(f"Created balanced test batch: {num_to_run} transactions ({len(sample_fraud)} Fraud, {len(sample_normal)} Normal)")

    results_list = []
    correct_predictions = 0

    # Use range(num_to_run) to traverse the rows of df_test
    for i in tqdm(range(num_to_run), desc="Batch Processing"):
        try:
            # Obtain the data object of the current row
            current_row = df_test.iloc[i]
            
            # === Obtain the original index ===
            # original_index is the line number of this line in the original file
            original_index = df_test.index[i] 

            actual_fraud_label = current_row['fraud']

            # Run orchestration
            # Pass the original index to orchestration to ensure that it reads the correct data rows
            results = run_mas_orchestration(
                target_index=original_index, 
                analyst_model=analyst_llm,
                skeptic_model=skeptic_llm
            )

            if "error" in results:
                logger.error(f"Processing failed for index {original_index}: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            predicted_fraud_label = parse_decision_to_binary(final_decision)

            is_correct = (predicted_fraud_label == actual_fraud_label)
            if is_correct:
                correct_predictions += 1

            results_list.append({
                "index": original_index, # Recording the original index is convenient for traceability
                "actual_label": actual_fraud_label,
                "predicted_label": predicted_fraud_label,
                "is_correct": is_correct,
                "final_decision_text": final_decision,
                "full_dialogue": format_dialogue_to_text(dialogue)
            })

        except Exception as e:
            logger.error(f"Critical error processing index {i}: {e}", exc_info=True)

    if not results_list:
        logger.error("No successful results generated.")
        return

    # Save Results
    df_results = pd.DataFrame(results_list)
    df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    logger.info("--- Batch processing completed ---")
    logger.info(f"Detailed results (including natural language dialogue) saved to: {OUTPUT_CSV_FILE}")

    final_accuracy = (correct_predictions / num_to_run) * 100
    print("\n" + "=" * 30)
    print("--- Final Accuracy Report ---")
    print("=" * 30)
    print(f"Total transactions processed: {num_to_run}")
    print(f"Correct predictions:        {correct_predictions}")
    print(f"Accuracy:                   {final_accuracy:.2f}%")
    print("=" * 30 + "\n")


if __name__ == "__main__":
    logger.info("--- [Mode 2: Batch Evaluation] ---")

    run_batch_evaluation()
