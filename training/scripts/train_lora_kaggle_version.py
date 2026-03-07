# training/scripts/train_lora.py
import os
import argparse
import torch
import re
import random
import signal
import matplotlib.pyplot as plt
import numpy as np
import sys
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    #DataCollatorForLanguageModeling,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# prepare_model_for_kbit_training only needed for QLoRA
try:
    from peft import prepare_model_for_kbit_training
except Exception:
    prepare_model_for_kbit_training = None

'''
def preprocess_logits_for_metrics(logits, labels):
    # logits: torch.Tensor on GPU
    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.argmax(logits, dim=-1)
'''
# ==================== Save Model on Interrupt (incomplete training) ====================

class SaveOnInterruptCallback(TrainerCallback):
    """Save the model at the end of the current step when Ctrl+C is received."""

    def on_step_end(self, args, state, control, **kwargs):
        # This callback is a placeholder to let the trainer know to listen for signals
        pass

#------------------Callback for calculating accuracy after several steps------------
class GenEvalCallback(TrainerCallback):
    def __init__(self, tokenizer, eval_dataset, every_steps=50, num_samples=50, threshold=0.5, output_dir=None):
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.every_steps = every_steps
        self.num_samples = num_samples
        self.threshold = threshold
        self.output_dir = output_dir
        self.trainer = None  # will be bound later

    def set_trainer(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        if self.trainer is None:
            return control  # skip if trainer not yet bound

        if state.global_step > 0 and state.global_step % self.every_steps == 0:
            metrics = evaluate_generation_accuracy(
                self.trainer.model,
                self.tokenizer,
                self.eval_dataset,
                num_samples=self.num_samples,
                threshold=self.threshold,
                output_dir=self.output_dir,
                plot_roc=True,
                global_step=state.global_step,
            )

            # ===== Write metrics into trainer.state.log_history =====
            self.trainer.state.log_history.append({
                "step": state.global_step,
                "gen_accuracy": metrics["gen_accuracy"],   # used for accuracy curve
                "gen_auc": metrics["auc"],                  # AUC curve
                "gen_parse_rate": metrics["parse_rate"],
                "gen_avg_confidence": metrics["avg_confidence"],
            })

            print(
                f"\n[GenEval] step={state.global_step} "
                f"acc={metrics['gen_accuracy']:.4f} "
                f"auc={metrics['auc'] if metrics['auc'] is not None else 'NA'} "
                f"parse_rate={metrics['parse_rate']:.3f} "
                f"fraud_rate={metrics['fraud_rate']:.3f} "
                f"avg_conf={metrics['avg_confidence'] if metrics['avg_confidence'] is not None else 'NA'} "
                f"n={metrics['eval_samples']} parsed={metrics['parsed_samples']} "
                f"thr={metrics['threshold']}\n"
            )
        return control

#------------------------------------------------------------------------

def handle_sigint(trainer):
    def signal_handler(sig, frame):
        print("\nCtrl+C received. Saving current model... Please wait, do not press Ctrl+C again.")
        trainer.save_model()
        trainer.save_state()
        print("Model saved to the output directory.")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)


#--------------New-----------------
# ========== Risk-level -> score (Approach 2) ==========
RISK_JSON_RE = re.compile(r'"risk_level"\s*:\s*"([^"]+)"', re.IGNORECASE)
RISK_TEXT_RE = re.compile(r'risk[_\s-]*level\s*[:=]\s*(high|medium|low)', re.IGNORECASE)

RISK_TO_SCORE = {
    "high": 0.9,
    "medium": 0.6,
    "low": 0.2,
}

CONF_JSON_RE = re.compile(r'"confidence"\s*:\s*("?)(\d{1,2})\1', re.IGNORECASE)
CONF_TEXT_RE = re.compile(r'confidence\s*[:=]\s*(\d{1,2})', re.IGNORECASE)

def parse_confidence(text: str):
    if not text:
        return None
    m = CONF_JSON_RE.search(text)
    if m:
        v = int(m.group(2))
        return max(0, min(10, v))
    m2 = CONF_TEXT_RE.search(text)
    if m2:
        v = int(m2.group(1))
        return max(0, min(10, v))
    return None

def parse_risk_level(text: str):
    """Extract risk_level (High/Medium/Low) from generated text."""
    if not text:
        return None

    m = RISK_JSON_RE.search(text)
    if m:
        return m.group(1).strip().lower()

    m2 = RISK_TEXT_RE.search(text)
    if m2:
        return m2.group(1).strip().lower()

    # fallback (brute-force keyword search)
    t = text.lower()
    if "risk_level" in t or "risk level" in t:
        if "high" in t:
            return "high"
        if "medium" in t:
            return "medium"
        if "low" in t:
            return "low"

    return None

def risk_level_to_score(risk_level: str, confidence: int | None = None):
    """
    Convert (risk_level, confidence) -> continuous risk_score in [0,1].
    This stabilizes ROC/AUC vs using only 3 discrete scores.

    Suggested mapping:
      High   : base 0.7 + (conf/10)*0.3
      Medium : base 0.4 + (conf/10)*0.3
      Low    : base 0.1 + (conf/10)*0.2
    If confidence missing -> use a default (e.g., 5).
    """
    if not risk_level:
        return None

    r = risk_level.strip().lower()
    conf = 5 if confidence is None else int(confidence)
    conf = max(0, min(10, conf))
    x = conf / 10.0

    if r == "high":
        return 0.7 + 0.3 * x
    if r == "medium":
        return 0.4 + 0.3 * x
    if r == "low":
        return 0.1 + 0.2 * x

    return None

def score_to_pred(score: float, threshold: float = 0.5):
    """score >= threshold -> fraud=1, else 0"""
    return 1 if score >= threshold else 0
#---------------------------------


@torch.no_grad()
def evaluate_generation_accuracy(
    model,
    tokenizer,
    eval_dataset,
    max_new_tokens=200,
    num_samples=200,
    threshold=0.5,
    output_dir=None,
    plot_roc=True,
    global_step=None,
):
    """
    Generation-based evaluation:
    - Parse risk_level from generated text -> risk_score
    - Use risk_score + threshold to obtain prediction
    - Compute accuracy / AUC / ROC
    - Print raw fraud ratio (proportion of fraud=1 in eval_dataset)
    """
    model.eval()

    # Raw fraud ratio (based on samples in eval_dataset that have a 'fraud' field)
    fraud_vals = []
    for i in range(len(eval_dataset)):
        ex = eval_dataset[i]
        if "fraud" in ex:
            fraud_vals.append(int(ex["fraud"]))
    fraud_rate = float(np.mean(fraud_vals)) if len(fraud_vals) else 0.0

    '''
    # Random sampling
    n = len(eval_dataset)
    idxs = list(range(n))
    random.shuffle(idxs)
    idxs = idxs[: min(num_samples, n)]
    '''
    # -------- Stratified sampling (guarantee both classes) --------
    n = len(eval_dataset)
    
    pos_idxs = []
    neg_idxs = []
    for j in range(n):
        exj = eval_dataset[j]
        if "fraud" not in exj:
            continue
        if int(exj["fraud"]) == 1:
            pos_idxs.append(j)
        else:
            neg_idxs.append(j)
    
    random.shuffle(pos_idxs)
    random.shuffle(neg_idxs)
    
    # Choose how many positives/negatives to sample
    # Rule: try to take at least a few positives, but never exceed available counts
    # You can tune min_pos if your fraud rate is extremely low.
    min_pos = 5  # <-- Use 5~20; set lower (e.g. 5 or 10) if fraud is very rare
    
    target_total = min(num_samples, len(pos_idxs) + len(neg_idxs))
    if target_total <= 0:
        idxs = []
    else:
        # Aim to include some positives; fill the rest with negatives
        k_pos = min(len(pos_idxs), max(min_pos, int(target_total * 0.2)))  # at least min_pos, or 20%
        k_neg = min(len(neg_idxs), target_total - k_pos)
    
        # If not enough negatives, fill with more positives; and vice versa
        if k_neg < target_total - k_pos:
            k_pos = min(len(pos_idxs), target_total - k_neg)
        if k_pos < target_total - k_neg:
            k_neg = min(len(neg_idxs), target_total - k_pos)
    
        idxs = pos_idxs[:k_pos] + neg_idxs[:k_neg]
        random.shuffle(idxs)

    print(f"[Stratified] sampled: total={len(idxs)} pos={sum(1 for t in idxs if int(eval_dataset[t]['fraud'])==1)} "
      f"neg={sum(1 for t in idxs if int(eval_dataset[t]['fraud'])==0)}")
    
    # -------- end stratified sampling --------

    y_true = []
    y_score = []
    conf_list = []
    parsed = 0
    total = 0
    correct = 0

    for i in idxs:
        ex = eval_dataset[i]
        if "fraud" not in ex:
            continue

        #prompt = tokenizer.decode(ex["input_ids"], skip_special_tokens=True)
        # Only take the prompt (without the answer) to avoid parroting, which lowers parse_rate
        pl = int(ex.get("prompt_len", 0))
        prompt_ids = ex["input_ids"][:pl] if pl > 0 else ex["input_ids"]
        prompt = tokenizer.decode(prompt_ids, skip_special_tokens=True)

        # Force a machine-readable JSON output, but keep natural-language explanation inside JSON
        prompt = prompt + (
            "\n\nReturn ONLY one JSON object (no extra text). "
            "Required keys: risk_level, confidence, explanation. "
            "risk_level must be exactly one of: High, Medium, Low. "
            "confidence must be an integer 0-10. "
            "explanation must be 1-3 sentences of natural language."
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        # gen_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        prompt_len_ids = inputs["input_ids"].shape[1]
        gen_only_ids = out_ids[0][prompt_len_ids:]
        gen_text = tokenizer.decode(gen_only_ids, skip_special_tokens=True)


        risk_level = parse_risk_level(gen_text)
        confidence = parse_confidence(gen_text)  # new
        score = risk_level_to_score(risk_level, confidence)  # new
        gt = int(ex["fraud"])

        total += 1

        if score is None:
            continue

        parsed += 1
        y_true.append(gt)
        y_score.append(float(score))

        if confidence is not None:
            conf_list.append(int(confidence))

        pred = score_to_pred(score, threshold=threshold)
        if pred == gt:
            correct += 1

    # Compute statistics
    acc = correct / parsed if parsed > 0 else 0.0
    parse_rate = parsed / total if total > 0 else 0.0

    # AUC + ROC (prefer sklearn; fall back to manual implementation)
    auc = None
    fpr = None
    tpr = None

    if len(set(y_true)) >= 2 and len(y_true) >= 5:
        try:
            from sklearn.metrics import roc_auc_score, roc_curve
            auc = float(roc_auc_score(y_true, y_score))
            fpr, tpr, _ = roc_curve(y_true, y_score)
        except Exception:
            # Manual ROC/AUC computation (simple and reliable)
            pairs = sorted(zip(y_score, y_true), key=lambda x: -x[0])
            P = sum(y_true)
            N = len(y_true) - P
            if P > 0 and N > 0:
                tp = fp = 0
                fpr_list = [0.0]
                tpr_list = [0.0]
                for s, yt in pairs:
                    if yt == 1:
                        tp += 1
                    else:
                        fp += 1
                    fpr_list.append(fp / N)
                    tpr_list.append(tp / P)
                fpr = np.array(fpr_list)
                tpr = np.array(tpr_list)
                auc = float(np.trapz(tpr, fpr))

    # Plot ROC curve
    if plot_roc and output_dir and (fpr is not None) and (tpr is not None) and (auc is not None):
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve (risk_score)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        # roc_path = os.path.join(output_dir, "roc_curve.png")
        roc_path = os.path.join(output_dir, f"roc_curve_step{global_step}.png") if global_step is not None else os.path.join(output_dir, "roc_curve.png")
        plt.savefig(roc_path, dpi=150, bbox_inches="tight")
        plt.close()

    return {
        "gen_accuracy": acc,
        "parse_rate": parse_rate,
        "eval_samples": total,
        "parsed_samples": parsed,
        "fraud_rate": fraud_rate,
        "auc": auc,
        "threshold": threshold,
        "avg_confidence": float(np.mean(conf_list)) if conf_list else None,
    }




#--------------New-----------------


# ─── Compute token-level accuracy ────────────────────────────────
def compute_metrics(eval_pred):
    pred_ids, labels = eval_pred   # pred_ids: (bs, seq), labels: (bs, seq)

    # transformers may return numpy or torch; handle both
    if not torch.is_tensor(pred_ids):
        pred_ids = torch.tensor(pred_ids)
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)

    mask = labels != -100
    correct = (pred_ids == labels) & mask
    acc = (correct.sum().float() / mask.sum().float()).item() if mask.sum() > 0 else 0.0
    return {"accuracy": acc}


def plot_training_history(log_history, output_dir):
    """
    Plot training loss + (optional) eval loss, and GenEval metrics (Gen Accuracy / AUC).
    This version is robust even if you DO NOT run Trainer.evaluate() (i.e., no eval_loss),
    because GenEval metrics are logged by your GenEvalCallback into trainer.state.log_history.
    """
    if not log_history:
        print("No log history found. Cannot plot.")
        return

    # --- Train loss (from Trainer logging) ---
    train_steps, train_losses = [], []

    # --- Eval loss (only if you enable Trainer evaluation) ---
    eval_loss_steps, eval_losses = [], []

    # --- GenEval metrics (written by GenEvalCallback) ---
    acc_steps, gen_accs = [], []
    auc_steps, gen_aucs = [], []
    parse_steps, parse_rates = [], []
    conf_steps, conf_vals = [], []

    for log in log_history:
        step = log.get("step", None)
        if step is None:
            continue

        # Train loss (Trainer logs "loss")
        if "loss" in log:
            train_steps.append(step)
            train_losses.append(log["loss"])

        # Eval loss (Trainer logs "eval_loss" if evaluation is enabled)
        if "eval_loss" in log:
            eval_loss_steps.append(step)
            eval_losses.append(log["eval_loss"])

        # GenEval: stored under "gen_accuracy" / "gen_auc" / "gen_parse_rate"
        if "gen_accuracy" in log and log["gen_accuracy"] is not None:
            acc_steps.append(step)
            gen_accs.append(float(log["gen_accuracy"]))

        if "gen_auc" in log and log["gen_auc"] is not None:
            auc_steps.append(step)
            gen_aucs.append(float(log["gen_auc"]))

        if "gen_parse_rate" in log and log["gen_parse_rate"] is not None:
            parse_steps.append(step)
            parse_rates.append(float(log["gen_parse_rate"]))

        if "gen_avg_confidence" in log and log["gen_avg_confidence"] is not None:
            conf_steps.append(step)
            conf_vals.append(float(log["gen_avg_confidence"]))


    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # ========== Top: Loss ==========
    if train_losses:
        ax1.plot(train_steps, train_losses, label="Train Loss", alpha=0.8)

    if eval_losses:
        ax1.plot(eval_loss_steps, eval_losses, label="Eval Loss", linewidth=2)

    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ========== Bottom: GenEval Metrics ==========
    # Gen Accuracy
    if gen_accs:
        ax2.plot(acc_steps, gen_accs, label="Gen Accuracy")

    # AUC
    if gen_aucs:
        ax2.plot(auc_steps, gen_aucs, label="AUC")

    # Parse rate (optional, useful for debugging)
    if parse_rates:
        ax2.plot(parse_steps, parse_rates, label="Parse Rate", alpha=0.8)

    if not (gen_accs or gen_aucs or parse_rates):
        ax2.text(
            0.5, 0.5,
            "No GenEval metrics recorded.\n(Ensure GenEvalCallback writes to log_history)",
            ha="center", va="center",
            transform=ax2.transAxes,
            color="gray"
        )

    if conf_vals:
        ax2.plot(conf_steps, conf_vals, label="Avg Confidence", alpha=0.8)

    ax2.set_ylabel("Metrics")
    ax2.set_xlabel("Training Steps")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Training Progress", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plot_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning script")
    parser.add_argument("--base_model", type=str, default="TencentARC/LLaMA-Pro-8B")
    parser.add_argument("--train_file", type=str, default="/kaggle/input/analyst-dataset1/sft_analyst_train.jsonl")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/lora_output")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=3) #May change
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--use_4bit", action="store_true", default=True, help="Enable 4-bit QLoRA (requires bitsandbytes)")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    #logging step = 1
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_file", type=str, default="/kaggle/input/analyst-dataset1/sft_analyst_valid.jsonl")
    
    # Fix for compatibility with Jupyter/Kaggle notebooks
    args = parser.parse_args(args=[])
    
    # Print arguments for confirmation
    print("Training arguments:")
    print(args)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ---- Load dataset ----
    ds = load_dataset("json", data_files=args.train_file, split="train")

    # ---- Load validation -----
    if args.eval_file:
        ds_eval = load_dataset("json", data_files=args.eval_file, split="train")
    else:
        ds_eval = None
    
    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # ---- Format supervised text ----
    # For base models, keep formatting stable and explicit.
    '''
    def format_text(ex):
        return f"{ex['input'].strip()}\n\n### Answer\n{ex['output'].strip()}"
    '''
    
    # ---- Tokenize & build labels (mask pad tokens with -100) ----
    def tokenize_fn(ex):
        # Explicit separator between prompt and answer
        prompt = f"{ex['input'].strip()}\n\n### Answer\n"
        full_text = prompt + ex['output'].strip() + tokenizer.eos_token
        
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=args.max_seq_len,
            padding=False, # Disable padding here; let DataCollator handle dynamic padding
            add_special_tokens=True
        )
        
        input_ids = tokenized["input_ids"]
        labels = input_ids.copy()

        # --- Core optimization: Mask out the prompt portion ---
        # Find the token length of the prompt and set the corresponding labels to -100
        # Note: We re-tokenize the prompt to get its length (or use simple lookup logic)
        tokenized_prompt = tokenizer(
            prompt, 
            truncation=True, 
            max_length=args.max_seq_len,
            add_special_tokens=True
        )
        prompt_len = len(tokenized_prompt["input_ids"])

        # Since add_special_tokens=True adds a BOS token, prompt_len may include BOS.
        # Simple masking logic:
        if prompt_len < len(labels):
            labels[:prompt_len] = [-100] * prompt_len
        else:
            # If truncation means even the prompt didn't fit, this sample is unusable (rare)
            labels = [-100] * len(labels)
        '''
        return {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"],
            "labels": labels
        }
        '''
        result = {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
            "prompt_len": prompt_len,   # new
        }
        if "fraud" in ex:
            result["fraud"] = int(ex["fraud"])
        return result

    
    ds_tok = ds.map(tokenize_fn, remove_columns=ds.column_names)
    
    ds_tok_eval = None
    if ds_eval is not None:
        #ds_tok_eval = ds_eval.map(tokenize_fn, remove_columns=ds_eval.column_names)
        ds_tok_eval = ds_eval.map(tokenize_fn, remove_columns=[c for c in ds_eval.column_names if c not in ["fraud"]])

    # =========================
    # Subsample!!!!!!!!!!!
    #Total analyst train: 13500
    #Total analyst validation: 500
    #Total skeptic train: 13500
    #Total skeptic validation: 500
    # =========================
    N_TRAIN = 1500   # Data used for training
    N_EVAL  = 200    # Data used for validation
    
    ds_tok = ds_tok.shuffle(seed=42)
    ds_tok = ds_tok.select(range(min(N_TRAIN, len(ds_tok))))
    
    if ds_tok_eval is not None:
        ds_tok_eval = ds_tok_eval.shuffle(seed=42)
        ds_tok_eval = ds_tok_eval.select(range(min(N_EVAL, len(ds_tok_eval))))
    
    print(f"[Subsample] train={len(ds_tok)} eval={len(ds_tok_eval) if ds_tok_eval is not None else 0}")
    
    # ---- Load base model (QLoRA or fp16 LoRA) ----
    if args.use_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except Exception as e:
            raise RuntimeError(
                "BitsAndBytesConfig not available. Install bitsandbytes and ensure compatible torch/cuda."
            ) from e

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        if prepare_model_for_kbit_training is None:
            raise RuntimeError(
                "prepare_model_for_kbit_training is not available. "
                "Please upgrade peft: pip install -U peft"
            )

        # Important for QLoRA stability + memory savings
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    else:
        # fp16 on GPU, fp32 on CPU
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto",
        )
    
    # ---- Memory-saving settings ----
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    
    # ---- Apply LoRA (keep it light to avoid OOM) ----
    # Start with attention projections only. You can later expand to MLP if VRAM allows.
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # Use this when stable
        #target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]

    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    
    # ---- Data collator ----
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        padding=True
    )
    
    # ---- Training arguments ----
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to="none",
        remove_unused_columns=False,
        # recommended for stability
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        # helps avoid occasional CPU memory spikes
        dataloader_pin_memory=True,

        # Important: must enable evaluation to plot validation curves
        eval_strategy="steps" if ds_tok_eval is not None else "no",
        eval_steps=args.save_steps if ds_tok_eval else None,
        per_device_eval_batch_size=args.batch_size,
        #Test for this
        prediction_loss_only=True,
    )
    
    gen_cb = GenEvalCallback(
        tokenizer,
        ds_tok_eval,
        every_steps=50,
        num_samples=40,
        threshold=0.5,
        output_dir=args.output_dir
    ) if ds_tok_eval else None

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        eval_dataset=ds_tok_eval,
        data_collator=data_collator,
        compute_metrics=None,
        callbacks=[gen_cb] if gen_cb else None
    )

    if gen_cb:
        gen_cb.set_trainer(trainer)
    
    def safe_interrupt_handler(signum, frame):
        print("\n\n>>> Ctrl+C detected. Emergency-saving current model... Please wait...")
        try:
            trainer.save_model()
            trainer.save_state()
            plot_training_history(trainer.state.log_history, args.output_dir)
            print(">>> Model saved successfully!")
        except Exception as e:
            print(f"Error while saving: {e}")
        finally:
            print("Exiting program...")
            sys.exit(130)

    signal.signal(signal.SIGINT, safe_interrupt_handler)
    # =============================

    print("Training started... (press Ctrl+C at any time to safely interrupt and save curves)")

    try:
        trainer.train()
    finally:
        # Whether training finishes normally or is interrupted, try to save & plot
        print("\nTraining finished/interrupted. Performing final model save and plotting curves...")
        trainer.save_model()
        trainer.save_state()
        plot_training_history(trainer.state.log_history, args.output_dir)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"\n LoRA training finished. Saved to: {args.output_dir}\n")

if __name__ == "__main__":
    main()
