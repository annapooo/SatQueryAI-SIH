"""
SatQuery AI — Task 7.18: VRSBench Single-Image Captioning QLoRA Adaptation
Trains a dedicated remote-sensing captioning adapter from PaliGemma 2 base model.
Outputs checkpoint to: outputs/checkpoints/qlora_vrsbench_captioning_v1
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
from eval.vrsbench.protocol import VRSBENCH_CAPTION_PROMPT, normalize_caption

SNAPSHOT_DIR = r"C:\Users\praga\OneDrive\Desktop\SIH2026\SatQueryAI-SIH\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
ALT_SNAPSHOT = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
BASE_MODEL_ID = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else ALT_SNAPSHOT

OUTPUT_DIR = "outputs/checkpoints/qlora_vrsbench_captioning_v1"
TRAIN_MANIFEST = "data/manifests/vrsbench_caption_train_split.jsonl"
DEV_MANIFEST = "data/manifests/vrsbench_caption_dev_split.jsonl"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    print("==================================================================")
    print(" SATQUERY AI — TASK 7.18: VRSBench CAPTIONING QLoRA TRAINING ")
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
    assert len(leakage) == 0, f"LEAKAGE DETECTED: {leakage}"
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

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"[Training] Trainable parameters: {trainable_count:,} / {total_count:,} ({trainable_count/total_count*100:.4f}%)")

    # 3. Setup Optimizer
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.01)

    # 4. Training Loop
    num_steps = 40
    grad_accum_steps = 2
    print(f"[Training] Starting optimization for {num_steps} steps (grad_accum={grad_accum_steps})...")

    model.train()
    model.config.use_cache = False
    optimizer.zero_grad()

    step_losses = []
    t_start = time.perf_counter()

    for step in range(1, num_steps + 1):
        # Round-robin or random selection
        sample = train_records[(step - 1) % len(train_records)]
        img_path = sample["image_path"]
        target = normalize_caption(sample["ground_truth_caption"])
        prompt = VRSBENCH_CAPTION_PROMPT

        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")

        inputs = processor(text=prompt, suffix=target, images=rgb_img, return_tensors="pt")
        if device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        outputs = model(**inputs)
        loss = outputs.loss / float(grad_accum_steps)
        loss.backward()

        if step % grad_accum_steps == 0 or step == num_steps:
            optimizer.step()
            optimizer.zero_grad()

        loss_val = float(loss.item() * grad_accum_steps)
        step_losses.append(loss_val)

        if step % 5 == 0 or step == num_steps:
            print(f"  [Step {step:02d}/{num_steps}] Loss: {loss_val:.4f} | Target: '{target[:45]}...'")

    t_duration = time.perf_counter() - t_start
    print(f"[Training] Optimization completed in {t_duration:.1f}s ({t_duration/num_steps:.2f}s/step).")

    # 5. Save Checkpoint
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[Training] Saving PEFT adapter and processor to: {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    # 6. Save Training Telemetry
    telemetry = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_name": "qlora_vrsbench_captioning_v1",
        "output_dir": OUTPUT_DIR,
        "base_model": BASE_MODEL_ID,
        "seed": 42,
        "num_steps": num_steps,
        "learning_rate": 1e-4,
        "batch_size": 1,
        "gradient_accumulation_steps": grad_accum_steps,
        "trainable_parameters": trainable_count,
        "total_parameters": total_count,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "v_proj"],
        "train_manifest": TRAIN_MANIFEST,
        "train_manifest_sha256": compute_file_sha256(TRAIN_MANIFEST),
        "train_samples_count": len(train_records),
        "duration_seconds": round(t_duration, 2),
        "initial_loss": round(step_losses[0], 4),
        "final_loss": round(step_losses[-1], 4),
        "step_losses": [round(l, 4) for l in step_losses],
        "runtime_environment": capture_runtime_environment()
    }

    telemetry_path = os.path.join(OUTPUT_DIR, "training_telemetry.json")
    with open(telemetry_path, "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2)
    print(f"[Training] Telemetry saved to: {telemetry_path}")
    print("==================================================================")
    print(" TRAINING COMPLETE ")
    print("==================================================================")


if __name__ == "__main__":
    main()
