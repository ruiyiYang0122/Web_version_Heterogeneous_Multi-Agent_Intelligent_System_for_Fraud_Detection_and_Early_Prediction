# File: app.py
import logging
import os
from flask import Flask, render_template, jsonify, request
from main import run_mas_orchestration as run_the_analysis_task
from llama_cpp import Llama

# --- New: Model Loading Settings ---
# Replace this path with the exact GGUF filename you downloaded
MODEL_GGUF_FILE = "llama-pro-8b.Q5_K_M.gguf"
MODEL_PATH = f"./models/{MODEL_GGUF_FILE}"


def load_global_model(model_path):
   """
    Load the Llama GGUF model once at Flask startup.
    """
    if not os.path.exists(model_path):
        app.logger.warning(f"--- Model file not found at {model_path} ---")
        app.logger.warning("--- LLM Agents will fall back to OpenAI API or mock mode ---")
        return None

    try:
        app.logger.info(f"--- Loading local GGUF model: {model_path} ---")
        app.logger.info("--- This may take a few minutes... ---")

        llm = Llama(
            model_path=model_path,
            n_gpu_layers=35,  # -1 means use the GPU as much as possible
            main_gpu=0,  # <-- *** New: Explicitly specify GPU 0 ***
            use_mmap=False,  # <-- *** New: Disable mmap ***
            n_ctx=4096,
            verbose=True
        )

        app.logger.info("--- Local GGUF model loaded successfully ---")
        return llm

    except Exception as e:
        app.logger.error(f"--- Failed to load GGUF model ---: {e} ---", exc_info=True)
        return None


# --- Flask App Initialization ---
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)

# --- Global Model Loading ---
# This will run once when you execute `python app.py`
# LLM_MODEL will hold the loaded Llama instance, or None
LLM_MODEL = load_global_model(MODEL_PATH)


@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')


@app.route('/run', methods=['POST'])
def run_analysis():
    """
    API endpoint to run the full MAS analysis.
    This is triggered by the 'Run Analysis' button.
    """
    app.logger.info("Received request to run MAS analysis...")
    try:
        # --- FIX: Get the row index sent from JavaScript ---
        data = request.get_json()
        target_index = data.get('index_to_test', 0)  # # Defaults to 0
        app.logger.info(f"Target transaction index: {target_index}")

        # --- FIX: Pass the (potentially loaded) model to the orchestration function ---
        results = run_the_analysis_task(
            target_index=target_index,
            llm_model=LLM_MODEL  # Pass in the globally loaded model
        )

        app.logger.info("MAS analysis complete. Returning results.")
        return jsonify(results)

    except Exception as e:
        # Log the full exception traceback
        app.logger.error("An unexpected error occurred:", exc_info=True)
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    # debug=True causes the model to load twice. Please disable debug in production.

    app.run(debug=False, host='127.0.0.1', port=5000)