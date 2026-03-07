# training/scripts/train_lora.py
import os
import argparse
import torch
import signal
import matplotlib.pyplot as plt
import numpy as np
import sys
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)

from peft import (
    LoraConfig,
    get_peft_model,
)

# prepare_model_for_kbit_training only needed for QLoRA
try:
    from peft import prepare_model_for_kbit_training
except Exception:
    prepare_model_for_kbit_training = None


# ==================== Save File When not completing the whole process ====================

class SaveOnInterruptCallback(TrainerCallback):
    """When Ctrl+C is received, save the model at the end of the current step"""
    def on_step_end(self, args, state, control, **kwargs):
        pass


def plot_training_history(log_history, output_dir):
    """Draw the loss and accuracy curves"""
    if not log_history:
        return

    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for log in log_history:
        step = log.get("step", None)
        if step is None: continue
        if "loss" in log:
            train_steps.append(step)
            train_losses.append(log["loss"])
        if "eval_loss" in log:
            eval_steps.append(step)
            eval_losses.append(log["eval_loss"])

    plt.figure(figsize=(10, 6))
    if train_losses:
        plt.plot(train_steps, train_losses, label='Train Loss')
    if eval_losses:
        plt.plot(eval_steps, eval_losses, label='Eval Loss', linewidth=2)
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training Progress")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Training curve saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    # parser.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3-70B-Instruct")
    parser.add_argument("--train_file", type=str, default="training/data/sft_skeptic_train.jsonl")
    parser.add_argument("--eval_file", type=str, default="training/data/sft_skeptic_valid.jsonl")
    parser.add_argument("--output_dir", type=str, default="training/output/skeptic_lora")

    parser.add_argument("--max_seq_len", type=int, default=512)
    
    # --- Adjust the training hyperparameter ---
    parser.add_argument("--epochs", type=float, default=1.0)  # 1 trun
    parser.add_argument("--lr", type=float, default=1e-4) 
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)

    parser.add_argument("--use_4bit", action="store_true", default=True) # 4bit
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--logging_steps", type=int, default=50) # Print every 50 steps
    parser.add_argument("--save_steps", type=int, default=200)   # Save once every 200 steps
    parser.add_argument("--eval_steps", type=int, default=200)   # Evaluate every 200 steps

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output Config:\n  Train: {args.train_file}\n  Eval: {args.eval_file}\n  Output: {args.output_dir}\n  Epochs: {args.epochs}")

    # ---- Load dataset ----
    ds = load_dataset("json", data_files=args.train_file, split="train")

    if args.eval_file:
        ds_eval = load_dataset("json", data_files=args.eval_file, split="train")
    else:
        ds_eval = None
    
    print(f"Dataset Size -> Train: {len(ds)}, Eval: {len(ds_eval) if ds_eval else 0}")

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Tokenize Function ----
    def tokenize_fn(ex):
        prompt = f"{ex['input'].strip()}\n\n### Answer\n"
        full_text = prompt + ex['output'].strip() + tokenizer.eos_token
        
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=args.max_seq_len,
            padding=False,
            add_special_tokens=True
        )
        
        input_ids = tokenized["input_ids"]
        labels = input_ids.copy()

        # Mask prompt
        tokenized_prompt = tokenizer(prompt, truncation=True, max_length=args.max_seq_len, add_special_tokens=True)
        prompt_len = len(tokenized_prompt["input_ids"])
        
        if prompt_len < len(labels):
            labels[:prompt_len] = [-100] * prompt_len
        else:
            labels = [-100] * len(labels)

        return {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"],
            "labels": labels
        }

    ds_tok = ds.map(tokenize_fn, remove_columns=ds.column_names)
    ds_tok_eval = None
    if ds_eval is not None:
        ds_tok_eval = ds_eval.map(tokenize_fn, remove_columns=ds_eval.column_names)

    # ---- Load Model ----
    if args.use_4bit:
        from transformers import BitsAndBytesConfig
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
        )
        model = prepare_model_for_kbit_training(model)
    else:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto",
        )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # ---- LoRA Config ----
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- Data Collator ----
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ---- Training Arguments ----
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        # save_total_limit=2,
        
        fp16=torch.cuda.is_available(),
        
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        dataloader_pin_memory=True,

        # Use eval_steps to control the evaluation frequency
        eval_strategy="steps" if ds_tok_eval else "no",
        eval_steps=args.eval_steps if ds_tok_eval else None,
        per_device_eval_batch_size=args.batch_size,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        eval_dataset=ds_tok_eval,
        data_collator=data_collator,
    )

    # ---- Safe Interrupt Handler ----
    def safe_interrupt_handler(signum, frame):
        print("\n>>> Ctrl+C detected. Saving model...")
        trainer.save_model()
        trainer.save_state()
        plot_training_history(trainer.state.log_history, args.output_dir)
        sys.exit(0)

    signal.signal(signal.SIGINT, safe_interrupt_handler)

    print("Training begins...")
    trainer.train()

    print("\nTraining completed. Saving...")
    trainer.save_model()
    trainer.save_state()
    plot_training_history(trainer.state.log_history, args.output_dir)
    print(f"Done. Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()

