"""
SatQuery AI — Task 7.19: VRSBench Single-Image Text-Guided Grounding QLoRA Adaptation
Trains a dedicated remote-sensing grounding adapter from PaliGemma 2 base model.
Outputs checkpoint to: outputs/checkpoints/qlora_vrsbench_grounding_v1
"""

import os
import sys
import gc
import json
import time
import random
import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath("."))
from eval.common.manifest import load_manifest, compute_file_sha256
from eval.common.protocol import capture_runtime_environment
from eval.vrsbench.grounding_protocol import build_grounding_prompt, format_grounding_box

SNAPSHOT_DIR = r"C:\Users\praga\OneDrive\Desktop\SIH2026\SatQueryAI-SIH\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
ALT_SNAPSHOT = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
BASE_MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else ALT_SNAPSHOT

OUTPUT_DIR = "outputs/checkpoints/qlora_vrsbench_grounding_v1"
TRAIN_MANIFEST = "data/manifests/vrsbench_grounding_train_split.jsonl"
DEV_MANIFEST = "data/manifests/vrsbench_grounding_dev_split.jsonl"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    print("==================================================================")
    print(" SATQUERY AI — TASK 7.19: VRSBench GROUNDING QLoRA TRAINING ")
    print("==================================================================")
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(TRAIN_MANIFEST):
        raise FileNotFoundError(f"Train manifest not found: {TRAIN_MANIFEST}")

    train_records = load_manifest(TRAIN_MANIFEST)
    print(f"[Training] Loaded {len(train_records)} training records from {TRAIN_MANIFEST}")

    # Leakage check against dev set
    dev_records = load_manifest(DEV_MANIFEST)
    eval_imgs = set(r["image_id"] for r in dev_records)
    train_imgs = set(r["image_id"] for r in train_records)
    leakage = train_imgs.intersection(eval_imgs)
    assert len(leakage) == 0, f"FATAL LEAKAGE DETECTED: {leakage}"
    print(f"[Training] Confirmed 0 overlap with dev evaluation set ({len(train_imgs)} train vs {len(eval_imgs)} eval).")

    # 1. Load Processor & 4-bit Base Model
    print(f"[Training] Loading processor and base model from: {BASE_MODEL_ID}")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0} if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    # 2. Setup LoRA
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()

    # 3. Training Loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    steps = 40
    grad_accum_steps = 2
    log_every = 5

    print(f"[Training] Starting QLoRA adaptation: {steps} steps, grad_accum={grad_accum_steps}, lr=1e-4")
    start_time = time.time()
    loss_history = []

    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0

    for step in range(1, steps + 1):
        rec = train_records[(step - 1) % len(train_records)]
        img_path = rec["image_path"]
        image = Image.open(img_path).convert("RGB")

        prompt = build_grounding_prompt(rec["query"])
        target = rec.get("ground_truth_raw", format_grounding_box(rec["ground_truth_box"]))

        inputs = processor(
            text=prompt,
            images=image,
            suffix=target,
            return_tensors="pt"
        ).to(device)

        outputs = model(**inputs)
        loss = outputs.loss / grad_accum_steps
        loss.backward()
        accum_loss += loss.item() * grad_accum_steps

        if step % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            current_loss = accum_loss / grad_accum_steps
            loss_history.append({"step": step, "loss": round(current_loss, 4)})
            if step % log_every == 0 or step == 1:
                elapsed = time.time() - start_time
                print(f"[Training] Step {step:02d}/{steps:02d} | Loss: {current_loss:.4f} | Elapsed: {elapsed:.1f}s")
            accum_loss = 0.0

    total_duration = time.time() - start_time
    print(f"[Training] Training complete in {total_duration:.1f}s.")

    # 4. Save Checkpoint
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    # 5. Save Training Metadata
    metadata = {
        "task": "Task 7.19 — VRSBench Single-Image Text-Guided Grounding QLoRA Adaptation",
        "base_model": "google/paligemma2-3b-pt-224",
        "checkpoint_dir": OUTPUT_DIR,
        "seed": 42,
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "batch_size": 1,
        "gradient_accumulation_steps": grad_accum_steps,
        "training_steps": steps,
        "lora_rank": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "quantization": "4-bit NF4",
        "train_samples_count": len(train_records),
        "train_unique_images": len(train_imgs),
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "total_training_duration_seconds": round(total_duration, 2),
        "train_manifest": TRAIN_MANIFEST,
        "runtime_environment": capture_runtime_environment()
    }

    meta_path = os.path.join(OUTPUT_DIR, "training_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[Training] Checkpoint and metadata saved to: {OUTPUT_DIR}")
    print("==================================================================")


if __name__ == "__main__":
    main()
