"""M3: QLoRA / LoRA fine-tuning script for Marathi government welfare scheme QA.

Run:
    python scripts/train_lora.py --config configs/train_lora.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import write_report


class CsvLossCallback(TrainerCallback):
    """Log training loss every logging_steps to reports/training/loss.csv."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "epoch", "loss", "learning_rate"])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                state.global_step,
                round(float(logs.get("epoch", 0.0)), 4),
                round(float(logs["loss"]), 6),
                logs.get("learning_rate", ""),
            ])


def load_train_dataset(train_path: Path, tokenizer: AutoTokenizer, max_seq_len: int) -> Dataset:
    records = []
    with train_path.open("r", encoding="utf-8") as f:
        for ln in f:
            obj = json.loads(ln)
            msgs = obj["messages"]
            # Use conversational prompt/completion format so TRL computes loss ONLY on the Marathi assistant answer
            records.append({
                "prompt": msgs[:2],
                "completion": [msgs[2]],
            })
    return Dataset.from_list(records)


def run_training(
    cfg: dict[str, Any],
    model_id: str,
    seq_len: int,
    use_4bit: bool,
    batch_size: int | None = None,
    grad_accum: int | None = None,
) -> dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    has_cuda = torch.cuda.is_available()
    bnb_config = None
    if has_cuda and use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model_kwargs: dict[str, Any] = {
        "device_map": "auto" if has_cuda else None,
        "dtype": torch.float16 if has_cuda else torch.float32,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )

    dataset = load_train_dataset(ROOT / cfg["train_file"], tokenizer, seq_len)

    output_dir = ROOT / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_csv = ROOT / cfg["loss_log_csv"]

    bs = int(batch_size if batch_size is not None else cfg["per_device_train_batch_size"])
    ga = int(grad_accum if grad_accum is not None else cfg["gradient_accumulation_steps"])

    # Build SFTConfig compatible with installed TRL version
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "_checkpoints"),
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "per_device_train_batch_size": bs,
        "gradient_accumulation_steps": ga,
        "learning_rate": float(cfg["learning_rate"]),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "warmup_steps": int(cfg.get("warmup_steps", 8)),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_strategy": str(cfg.get("save_strategy", "steps")),
        "save_steps": int(cfg.get("save_steps", 40)),
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "fp16": bool(has_cuda),
        "bf16": False,
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)) if has_cuda else False,
        "optim": "paged_adamw_8bit" if (has_cuda and use_4bit) else "adamw_torch",
        "seed": seed,
        "report_to": "none",
        "max_length": seq_len,
        "packing": False,
        "completion_only_loss": True,
        "use_cpu": not has_cuda,
    }
    try:
        sft_args = SFTConfig(**sft_kwargs)
    except TypeError:
        # Fallback if TRL expects max_seq_length instead of max_length
        sft_kwargs["max_seq_length"] = sft_kwargs.pop("max_length")
        sft_args = SFTConfig(**sft_kwargs)

    loss_cb = CsvLossCallback(loss_csv)
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[loss_cb],
    )

    t0 = time.time()
    train_res = trainer.train()
    elapsed = time.time() - t0

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save base_model metadata so inference knows exact base model used
    meta = {
        "base_model": model_id,
        "use_4bit": use_4bit,
        "max_seq_length": seq_len,
        "batch_size": bs,
        "grad_accum": ga,
        "train_examples": len(dataset),
        "train_runtime_sec": round(elapsed, 2),
        "train_loss": round(float(train_res.training_loss), 6),
        "global_step": int(train_res.global_step),
    }
    (output_dir / "adapter_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_lora.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    model_id = cfg["base_model"]
    seq_len = int(cfg["max_seq_length"])
    use_4bit = bool(cfg.get("use_4bit", True))
    changes: list[str] = []

    try:
        meta = run_training(cfg, model_id, seq_len, use_4bit)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        err_msg = str(e)
        if "out of memory" in err_msg.lower() or "cuda" in err_msg.lower():
            changes.append(f"Primary run ({model_id}, seq_len={seq_len}, bs={cfg['per_device_train_batch_size']}) failed: {err_msg[:200]}")
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            # Try batch_size=1, grad_accum=16 first, then fallback model
            try:
                changes.append(f"Retrying {model_id} with batch_size=1, grad_accum=16, seq_len=576")
                meta = run_training(cfg, model_id, 576, use_4bit, batch_size=1, grad_accum=16)
            except Exception as e2:
                changes.append(f"Retry failed ({str(e2)[:160]}); switching to fallback model {cfg['fallback_model']}")
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                model_id = cfg["fallback_model"]
                meta = run_training(cfg, model_id, 576, use_4bit, batch_size=1, grad_accum=16)
        else:
            raise

    date_str = datetime.now().strftime("%Y-%m-%d")
    run_report = ROOT / cfg["run_report_dir"] / f"run_{date_str}.md"
    lines = [
        f"# LoRA Fine-Tuning Run Report ({date_str})",
        "",
        f"- **Base Model**: `{meta['base_model']}`",
        f"- **4-bit QLoRA**: `{meta['use_4bit']}`",
        f"- **Max Sequence Length**: {meta['max_seq_length']}",
        f"- **Training Examples**: {meta['train_examples']}",
        f"- **Epochs**: {cfg['num_train_epochs']} | **LoRA Rank**: {cfg['lora']['r']} | **LR**: {cfg['learning_rate']}",
        f"- **Effective Batch Size**: {int(cfg['per_device_train_batch_size']) * int(cfg['gradient_accumulation_steps'])}",
        f"- **Global Steps**: {meta['global_step']}",
        f"- **Final Training Loss**: {meta['train_loss']}",
        f"- **Runtime**: {meta['train_runtime_sec']} seconds",
        f"- **Adapter Saved To**: `{cfg['output_dir']}`",
        f"- **Loss Log**: `{cfg['loss_log_csv']}`",
        "",
        "## Adjustments / Fallbacks Triggered",
        "",
        *(["- " + c for c in changes] if changes else ["- None (primary configuration completed cleanly)."]),
        "",
    ]
    write_report(run_report, "\n".join(lines))
    print(f"Training complete! Final loss={meta['train_loss']} in {meta['train_runtime_sec']}s -> {run_report}")


if __name__ == "__main__":
    main()
