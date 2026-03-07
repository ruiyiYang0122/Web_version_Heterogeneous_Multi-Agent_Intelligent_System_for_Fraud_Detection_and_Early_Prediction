# Heterogeneous Multi-Agent System for Fraud Detection (Local LLM Version)

- Dataset Source: https://www.kaggle.com/datasets/ealaxi/banksim1/data
- Base Llama Model Source: https://huggingface.co/meta-llama
- Previous Version (Private API version): https://github.com/huitusama/Heterogeneous_Multi-Agent_Intelligent_System_for_Fraud_Detection_and_Early_Prediction.git

This project implements a Heterogeneous Multi-Agent System (MAS) for analyzing financial transactions to detect fraud. The system uses a "debate" framework where different AI agents collaborate to analyze a transaction, challenge initial findings, and reach a synthesized conclusion.

**Major Updates:**
1. **Streamlined Operation Mode:** This version is optimized exclusively for local privacy, offline execution, and **Batch Evaluation**. The previous interactive Web Demo (`app.py`) has been deprecated.
2. **Model Upgrades:** The core engine has been replaced from Llama-Pro to `Meta-Llama-3-8B-Instruct` (or lightweight Qwen models). The agent roles (Analyst and Skeptic) have been deeply fine-tuned using domain-specific LoRA adapters.
3. **Performance Improvements:** The fine-tuned models are quantized to the `Q4_K_M` (4-bit) format, which significantly reduces the memory footprint (approx. 4,684 MiB). During testing, this approach achieved a robust 78.00% accuracy and an 0.8151 F1-Score.

The system is "heterogeneous" because it combines:
- **Tool-based Agents (`FeatureAgent`):** Responsible for data loading, retrieval, and feature engineering from historical data.
- **Local LLM-based Agents (`AnalystAgent`, `SkepticAgent`):** Use locally loaded GGUF models for reasoning, hypothesis generation, critique, and decision-making.

---

## Setup and Installation

### 1. Prerequisites
- Python 3.9+
- Sufficient hardware to run quantized large models (e.g., 8B or 1.5B parameter models). An NVIDIA GPU is highly recommended for faster inference.

### 2. Installation
1. Clone this repository:
    ```bash
    git clone <your-repo-url>
    cd <your-repo-directory>
    ```

2. Create and activate a virtual environment (Recommended):
    ```bash
    python -m venv venv
    # Windows:
    venv\Scripts\activate
    # Linux/Mac:
    source venv/bin/activate
    ```

3. Install the required packages:
    *Note: To enable GPU acceleration, you may need specific compilation arguments when installing `llama-cpp-python`*.
    ```bash
    pip install -r requirements.txt
    ```

### 3. Model Preparation (GGUF)
The system requires loading two independent LoRA fine-tuned models to drive the Analyst and Skeptic agents respectively.

1. Create a folder named `models` in the root of your project directory.
2. Place your fine-tuned and quantized models into this folder (default format is `Q4_K_M`).
3. Ensure the filenames match the configuration in `batch_predict.py`. For example:
   - `qwen2.5-1.5b-q4_k_m_analyst.gguf`
   - `qwen2.5-1.5b-q4_k_m_skeptic.gguf`

### 4. Data Preparation and Processing Pipeline

The system is specifically designed for a custom dataset (based on `bs140513_032310.csv`) and requires the following strict processing steps before it can be used by the agents:

**Step 1: Obtain and Manually Split the Data**
1. Obtain the original `bs140513_032310.csv` dataset file (from the [BankSim](https://www.kaggle.com/datasets/ealaxi/banksim1/data) dataset).
2. Manually split the CSV file into two separate files:
   - `new_train.csv`: Historical data used as training/context, from which the `FeatureAgent` extracts customer behavioral features.
   - `new_test.csv`: Contains the test transactions for the system to predict and evaluate.
   - **Important:** Both files **must** retain the original `fraud` label column to allow comparison against ground truth during batch evaluation.

**Step 2: Place the Files**
Place the split `new_train.csv` and `new_test.csv` files into the `/data` folder under the project root directory.

**Step 3: Run the Preprocessing Script (`preprocess.py`)**

Open your terminal and run the following command:
```bash
python preprocess.py
```

**How it works:**
1. The script reads the raw `bs140513_032310.csv` from the `/data` directory.
2. It applies automatic memory optimization (`reduce_mem_usage`), downcasting numeric columns to the smallest feasible dtype and converting low-cardinality string columns to `category`.
3. It separates all fraud and normal records, then constructs two datasets with different sampling strategies:
   - **Test Set (`test_sample.parquet`):** Preserves the real-world fraud rate (~1.2%) by sampling 1,000 fraud transactions and ~82,000 normal transactions proportionally. This set is used by `batch_predict.py` for unbiased evaluation.
   - **Training Set (`train_sample.parquet`):** Uses all remaining fraud samples and downsamples normal transactions to a 1:1 ratio (fraud:normal), creating a balanced dataset suitable for SFT fine-tuning. The balanced ratio prevents the model from learning a trivial "always predict normal" strategy.
4. Both sets are saved in `.parquet` format for efficient I/O during downstream tasks.

**Step 4: Build SFT Fine-Tuning Datasets (`build_sft_dataset.py`)**

After `preprocess.py` has generated `train_sample.parquet`, run:
```bash
python training/scripts/build_sft_dataset.py
```

**How it works:**
1. The script loads `train_sample.parquet` and feeds each transaction through the `FeatureAgent` to produce structured evidence packages containing both target transaction fields (customer, merchant, amount, category, fraud label) and contextual features (historical averages, past fraud counts, merchant fraud rates, etc.).
2. For each transaction, it generates diverse training examples using several randomization techniques:
   - **Format diversity:** Evidence text is rendered in three styles — bullet-point, inline-separated, and narrative.
   - **Field-level variation:** Key names are randomly synonymized (e.g., `customer` → `client`), currency formats are varied, and a random subset of fields may be dropped or reordered.
   - **Target diversity:** Analyst outputs include a heuristic risk score, variable subsets of evidence bullets, and multiple explanation templates. Skeptic outputs draw from randomized pools of uncertainties, alternative explanations, and recommended verification checks.
3. The dataset is split into train and validation subsets (default 90/10), producing four JSONL files under `training/data/`:
   - `sft_analyst_train.jsonl` / `sft_analyst_valid.jsonl`
   - `sft_skeptic_train.jsonl` / `sft_skeptic_valid.jsonl`

Each JSONL record contains an `input` field (the role-specific prompt with evidence) and an `output` field (the expected structured response with JSON and free-text explanation).

---

## Model Fine-Tuning and Merging Pipeline

After the SFT datasets are prepared, the following pipeline produces the final quantized GGUF models used by the system.

### 1. LoRA Fine-Tuning (`train_lora.py`)

Train separate LoRA adapters for the Analyst and Skeptic roles:
```bash
# Analyst
python training/scripts/train_lora.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --train_file training/data/sft_analyst_train.jsonl \
  --eval_file training/data/sft_analyst_valid.jsonl \
  --output_dir training/output/analyst_lora \
  --use_4bit --max_seq_len 1024 --epochs 1 --lr 2e-4 --batch_size 1 --grad_accum 32

# Skeptic
python training/scripts/train_lora.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --train_file training/data/sft_skeptic_train.jsonl \
  --eval_file training/data/sft_skeptic_valid.jsonl \
  --output_dir training/output/skeptic_lora \
  --use_4bit --max_seq_len 1024 --epochs 1 --lr 1e-4 --batch_size 1 --grad_accum 8
```

**Key training details:**
- **Quantized training (QLoRA):** The base model is loaded in 4-bit NF4 quantization via `BitsAndBytesConfig`, with `prepare_model_for_kbit_training` applied before attaching LoRA. This allows fine-tuning on consumer GPUs with limited VRAM.
- **LoRA configuration:** Adapters are applied to the attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) with rank `r=8`, `alpha=16`, and dropout `0.05`.
- **Prompt masking:** During tokenization, the prompt portion of each example is masked with `-100` labels so the model only learns to generate the answer, not to reproduce the prompt.
- **Interrupt safety:** A `SIGINT` handler ensures the current checkpoint and training curves are saved if training is interrupted with Ctrl+C.

Each training run produces a LoRA checkpoint directory containing the adapter weights and configuration.

### 2. LoRA Merge (`merge-lora.ipynb`)

The LoRA adapter must be merged back into the base model to produce a standalone model suitable for GGUF conversion.

**Process (executed in a Kaggle/Colab notebook):**
1. Load the full-precision base model (e.g., `Qwen/Qwen2.5-1.5B-Instruct`) in `bfloat16`.
2. Attach the trained LoRA checkpoint using `PeftModel.from_pretrained()`.
3. Call `model.merge_and_unload()` to permanently fold the adapter weights into the base model matrices and remove the PEFT wrapper.
4. Save the merged model and tokenizer to disk, then upload to Hugging Face Hub for the next stage.

This step is performed once per role, producing two merged model repositories (e.g., `RuiyiYang/analyst_trained_qwen` and `RuiyiYang/skeptic_trained_qwen`).

### 3. GGUF Quantization (`convert_to_guff.ipynb`)

The merged Hugging Face models are converted to the GGUF format for efficient local inference via `llama-cpp-python`.

**Process (executed in a Colab notebook):**
1. Download the merged model from Hugging Face using `snapshot_download()`.
2. Convert to FP16 GGUF using `llama.cpp`'s `convert_hf_to_gguf.py`.
3. Quantize the FP16 GGUF to `Q4_K_M` (4-bit with K-quant medium) using the compiled `llama-quantize` binary.

The resulting GGUF files are compact (typically under 2 GB for the 1.5B model) and can be loaded directly by the system's `batch_predict.py`. Place them in the `models/` directory as described in the Setup section.

## How to Use & Parameter Tuning

This system currently only supports **Batch Evaluation Mode**, which is used for quantitative analysis to calculate the system's accuracy and output detailed dialogue logs.

### 1. Adjusting Core Parameters

Before running the evaluation, you can adjust the following core parameters within the source code to control the system's behavior:

**A. Adjusting Model Type and Test Sample Size (`batch_predict.py`):**
Open `batch_predict.py` and modify the following variables according to your models and testing needs:
```python
# Replace with your actual fine-tuned model filenames
ANALYST_MODEL_FILE = "qwen2.5-1.5b-q4_k_m_analyst.gguf"
SKEPTIC_MODEL_FILE = "qwen2.5-1.5b-q4_k_m_skeptic.gguf"

# Set the total number of transactions you wish to test in this batch
# (The system automatically performs balanced sampling of fraud/normal labels)
TRANSACTIONS_TO_TEST = 200
```

**B. Adjusting Maximum Debate Turns (Max Turns):**
The maximum number of turns for the agent debate is explicitly defined within the orchestration logic. Please open `main.py` and locate the `run_mas_orchestration` function. Under step `# === 8. Form Initial Hypothesis (CA) ===`, you can find the `MAX_DEBATE_ROUNDS` variable that controls the while loop:
```python
        # === 8. Form Initial Hypothesis (CA) ===
        MAX_DEBATE_ROUNDS = 2  # <--- Modify this variable
        current_round = 1
        is_consensus_reached = False
```
Increasing this value allows the Analyst and Skeptic to engage in deeper debates but will increase inference time. Decreasing the value will yield faster execution but may result in less thorough analysis.

### 2. Running the Batch Evaluation

1. Ensure that any previous instances that might occupy VRAM are closed.
2. Run the script in your terminal:
```bash
python batch_predict.py
```

3. **Execution Process**:
    * The script loads both the Analyst and Skeptic local GGUF models into memory.
    * It reads the pre-processed `.parquet` dataset.
    * It uses `tqdm` to display a progress bar while evaluating row by row.
    * An ultimate parser extracts the `<DECISION>` tags while bypassing conditional statements generated by the models.

4. **Reviewing Results**:
    * Upon completion, an overall `Accuracy` report will be printed in the console.
    * A detailed breakdown (including actual labels, predicted labels, final decision texts, and human-readable full multi-agent dialogue logs) will be automatically saved to `batch_prediction_results_with_dialogue.csv` in your root directory.

---

### 3. About `batch_predict.py` vs `batch_predict2.0.py`

- **`batch_predict.py`:** The standard evaluation script with **no interrupt protection**. If the process is terminated mid-run, all progress will be lost and the evaluation must be restarted from scratch.
- **`batch_predict2.0.py`:** Originally developed for large-scale testing (2,000 transactions), this version introduces **interrupt protection**. It saves processed results in real-time, so if the program is interrupted, a subsequent run will automatically scan the existing output, skip already-processed transactions, and resume from where it left off.

---


## Troubleshooting

* **Error: `One or both models failed to load. Aborting.`**
    * This indicates a failure to load the models. Verify that the GGUF filenames inside the `models/` directory exactly match the strings assigned in `batch_predict.py`.

* **Extremely slow inference speed:**
    * Ensure that `llama-cpp-python` is properly compiled with CUDA/Metal support. Also, check that an appropriate value for `n_gpu_layers` is set when initializing the `Llama` instance (it is defaulted to 35 layers offloaded to the GPU in the script).

---

## Appendix: Model Fine-Tuning Reference (For Development)

If you need to re-train the LoRA adapters, you may reference the following command snippet:

```bash
.\venv\Scripts\python.exe .\training\scripts\train_lora.py `
  --use_4bit `
  --max_seq_len 1024 `
  --train_file .\training\data\sft_analyst_train.jsonl `
  --output_dir .\training\output\analyst_lora `
  --epochs 1 `
  --lr 2e-4 `
  --batch_size 1 `
  --grad_accum 32 `
  --eval_file .\training\data\sft_analyst_valid.jsonl
```






