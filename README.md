# Heterogeneous Multi-Agent System for Fraud Detection — Web Demo

- Dataset Source: https://www.kaggle.com/datasets/ealaxi/banksim1/data
- Base Model Source: https://huggingface.co/meta-llama

> **For complete training and batch testing, please see：** https://github.com/ruiyiYang0122/Local_Llama_Heterogeneous_Multi-agent_Intelligent_system_for_fraud_detection_and_early_prediction.git

This is the **Web Demo** version of the Heterogeneous Multi-Agent System (MAS) for fraud detection. It provides an interactive web interface that allows you to select individual transactions from the test dataset and observe the full multi-agent debate process in real time.

The system uses a "debate" framework where locally deployed LLM agents collaborate to analyze a transaction — forming hypotheses, challenging findings, and synthesizing a final fraud/legitimate decision.

The system is "heterogeneous" because it combines:
- **Tool-based Agent (`FeatureAgent`):** Handles data loading, retrieval, and feature engineering from historical transaction data.
- **LLM-based Agents (`CoordinatorAgent`, `ReviewerAgent`, `ReportAgent`):** Use locally loaded GGUF models for reasoning, hypothesis generation, critique, and report generation.

---

## Project Structure

```
├── app.py                  # Flask web server (entry point)
├── main.py                 # MAS orchestration logic
├── agents/
│   ├── base_agent.py       # Base class for all agents
│   ├── llm_agents.py       # CoordinatorAgent, ReviewerAgent, ReportAgent
│   ├── tool_agents.py      # FeatureAgent (data extraction & feature engineering)
│   └── __init__.py
├── utils/
│   ├── recorder.py         # Dialogue logging
│   └── __init__.py
├── templates/
│   └── index.html          # Web UI (Tailwind CSS + marked.js)
├── data/
│   ├── test_sample.parquet # Test transactions for analysis
│   └── train_sample.parquet# Reference data for contextual feature extraction
├── models/                 # Place your GGUF model files here
└── requirements.txt
```

---

## Setup and Installation

### 1. Prerequisites

- Python 3.9+
- An NVIDIA GPU is highly recommended for faster inference

### 2. Installation

```bash
git clone https://github.com/ruiyiYang0122/Web_version_Heterogeneous_Multi-Agent_Intelligent_System_for_Fraud_Detection_and_Early_Prediction.git
cd Web_version_Heterogeneous_Multi-Agent_Intelligent_System_for_Fraud_Detection_and_Early_Prediction
```

Create and activate a virtual environment (recommended):
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

> **Note:** To enable GPU acceleration, you may need specific compilation flags when installing `llama-cpp-python`. Refer to the [llama-cpp-python documentation](https://github.com/abetlen/llama-cpp-python) for details.

### 3. Model Preparation

The system requires **two** independently fine-tuned GGUF models to drive the Analyst and Skeptic agents.

1. Create a `models/` folder in the project root (if it doesn't exist).
2. Place your quantized GGUF model files into this folder. The default expected filenames are:
   - `llama-3-8b-q4_k_m_analyst.gguf`
   - `llama-3-8b-q4_k_m_skeptic.gguf`
3. If your model filenames differ, update the paths in `app.py`:
   ```python
   ANALYST_MODEL_PATH = "./models/your_analyst_model.gguf"
   SKEPTIC_MODEL_PATH = "./models/your_skeptic_model.gguf"
   ```

---

## How to Run

1. Start the Flask server:
   ```bash
   python app.py
   ```
2. Open your browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```
3. Enter a **transaction index** (row number from the test dataset) in the input field.
4. Click **"Run Analysis"** and wait for the multi-agent debate to complete (typically 30–60 seconds).

---

## Web UI

The interface consists of two main panels:

| Panel | Description |
|---|---|
| **Agent Communication Log** (left) | Displays the real-time dialogue between agents, including timestamps and agent roles (Coordinator, Reviewer, FeatureAgent, System) |
| **Final Report** (right) | Renders the final fraud assessment report in Markdown format, including Executive Summary, Key Evidence table, and Conclusion |

<img width="2067" height="1242" alt="web" src="https://github.com/user-attachments/assets/969eaea0-3676-49ce-965c-32dfb60d2fac" />

---

## System Architecture

The analysis flow for each transaction:

```
User selects transaction index
       ↓
FeatureAgent extracts evidence package
  (transaction details + contextual features from historical data)
       ↓
CoordinatorAgent (Analyst) forms initial hypothesis
       ↓
ReviewerAgent (Skeptic) critiques the hypothesis
       ↓
CoordinatorAgent synthesizes updated decision
       ↓
  (Repeat debate if no consensus, max 2 rounds)
       ↓
ReportAgent generates final Markdown report
       ↓
Results displayed in Web UI
```

---

## Troubleshooting

- **`One or both models failed to load`** — Verify that the GGUF filenames in `models/` match the paths configured in `app.py`.
- **Slow inference** — Ensure `llama-cpp-python` is compiled with CUDA support. Check that `n_gpu_layers` in `app.py` is set appropriately for your GPU.
- **Report not rendering** — Clear your browser cache and reload. The report panel uses `marked.js` to render Markdown to HTML.


