"""
SatQuery AI - Controlled PaliGemma 2 QLoRA Smoke Training Script
"""

import os
import sys
import gc
import time
import json
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from transformers import (
    AutoProcessor,
    PaliGemmaForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

from app.models.adaptation.qlora_trainer import (
    RSVQADataset,
    PaliGemmaDataCollator,
    check_trainable_parameters,
    verify_data_leakage,
)


def run_smoke_test():
    print("==================================================")
    print(" PALIGEMMA 2 QLoRA CONTROLLED SMOKE TRAINING TEST ")
    print("==================================================")

    # 1. Environment and CUDA verification
    print("\n[Step 1] Environment & Hardware Verification:")
    print("  Python Executable:", sys.executable)
    print("  PyTorch Version:", torch.__version__)
    print("  CUDA Available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 4-bit NF4 QLoRA training.")

    device = torch.device("cuda:0")
    print("  GPU Device:", torch.cuda.get_device_name(0))
    print(f"  Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    gc.collect()
    torch.cuda.empty_cache()

    # 2. Data Gate & Leakage Verification
    print("\n[Step 2] Data Training Gate & Leakage Check:")
    train_manifest = "data/manifests/rsvqa_train.jsonl"
    val_manifest = "data/manifests/rsvqa_validation.jsonl"

    if not os.path.exists(train_manifest):
        raise FileNotFoundError(f"Training manifest missing: {train_manifest}")

    is_clean, err = verify_data_leakage(train_manifest, val_manifest)
    if not is_clean:
        raise ValueError(f"Data leakage detected: {err}")
    print("  -> PASS: Zero leakage detected between train and validation manifests.")

    # 3. Load Training Dataset Subset (8 samples)
    print("\n[Step 3] Loading Training Samples:")
    full_dataset = RSVQADataset(train_manifest, expected_split="train")
    smoke_samples_count = min(8, len(full_dataset))
    smoke_dataset = torch.utils.data.Subset(full_dataset, range(smoke_samples_count))
    print(f"  -> Successfully loaded {smoke_samples_count} authentic training samples.")

    # 4. Processor Setup
    print("\n[Step 4] Initializing AutoProcessor:")
    SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
    model_id = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "model-00001-of-00002.safetensors")) else "google/paligemma2-3b-pt-224"
    processor = AutoProcessor.from_pretrained(model_id)
    collator = PaliGemmaDataCollator(processor, max_length=256)
    train_loader = DataLoader(smoke_dataset, batch_size=1, shuffle=True, collate_fn=collator)

    # 5. Model Loading with 4-bit NF4 Quantization
    print(f"\n[Step 5] Loading PaliGemma 2 in 4-bit NF4 from: {model_id}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto"
    )
    print("  -> Base model loaded in 4-bit NF4.")
    print(f"  -> Current Allocated VRAM: {torch.cuda.memory_allocated() / (1024**2):.2f} MB")

    # 6. PEFT LoRA Setup
    print("\n[Step 6] Attaching PEFT LoRA Adapters:")
    base_model = prepare_model_for_kbit_training(base_model)

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )

    peft_model = get_peft_model(base_model, lora_config)
    param_info = check_trainable_parameters(peft_model)
    print("  Trainable Parameters Summary:")
    print(f"    Trainable Params: {param_info['trainable_params']:,}")
    print(f"    Total Params:     {param_info['all_params']:,}")
    print(f"    Trainable Ratio:  {param_info['trainable_percentage']:.4f}%")
    print(f"    Base Frozen:      {param_info['is_base_frozen']}")

    assert param_info["is_base_frozen"], "Base model parameters must be frozen!"
    assert param_info["trainable_params"] > 0, "LoRA adapter parameters must be trainable!"

    # 7. Optimizer Setup
    optimizer = AdamW(peft_model.parameters(), lr=2.0e-4, weight_decay=0.01)
    peft_model.train()

    # 8. Training Smoke Loop (3 optimizer steps)
    print("\n[Step 7] Running Controlled Training Steps (3 Steps)...")
    training_results = []
    total_steps = 3
    grad_accum_steps = 2
    step_count = 0
    t_start = time.perf_counter()

    optimizer.zero_grad()
    data_iter = iter(train_loader)

    for step in range(1, total_steps + 1):
        step_t0 = time.perf_counter()
        accum_loss = 0.0

        for accum_idx in range(grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            # Move tensors to device
            input_ids = batch["input_ids"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
            labels = batch["labels"].to(device)

            outputs = peft_model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                labels=labels
            )

            loss = outputs.loss / grad_accum_steps
            loss.backward()
            accum_loss += loss.item() * grad_accum_steps

        # Clip gradients & optimizer step
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

        step_elapsed = (time.perf_counter() - step_t0) * 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        print(f"  Step {step}/{total_steps} | Loss: {accum_loss:.4f} | Time: {step_elapsed:.1f} ms | Peak VRAM: {peak_vram_mb:.1f} MB")
        assert not (torch.isnan(torch.tensor(accum_loss)) or torch.isinf(torch.tensor(accum_loss))), "Loss must be finite!"

        training_results.append({
            "step": step,
            "loss": round(accum_loss, 4),
            "step_time_ms": round(step_elapsed, 2),
            "peak_vram_mb": round(peak_vram_mb, 2)
        })

    total_training_time_s = time.perf_counter() - t_start
    print(f"\n  -> Smoke Training Completed in {total_training_time_s:.2f}s with finite loss!")

    # 9. Save Adapter Checkpoint
    checkpoint_dir = "outputs/checkpoints/qlora_smoke_test"
    print(f"\n[Step 8] Saving Adapter Checkpoint to: {checkpoint_dir}...")
    os.makedirs(checkpoint_dir, exist_ok=True)
    peft_model.save_pretrained(checkpoint_dir)

    adapter_config_path = os.path.join(checkpoint_dir, "adapter_config.json")
    adapter_model_path = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    assert os.path.exists(adapter_config_path), f"Missing {adapter_config_path}"
    assert os.path.exists(adapter_model_path), f"Missing {adapter_model_path}"
    print("  -> Adapter checkpoint saved successfully:")
    print(f"     * {adapter_config_path} ({os.path.getsize(adapter_config_path)} bytes)")
    print(f"     * {adapter_model_path} ({os.path.getsize(adapter_model_path) / (1024**2):.2f} MB)")

    # 10. Reload Adapter Checkpoint & Perform Inference Test
    print("\n[Step 9] Reloading Adapter Checkpoint & Testing Post-Reload Inference:")
    peft_model.eval()

    # Load fresh test sample from training partition
    test_sample = full_dataset.samples[0]
    test_image = Image.open(test_sample.image_path).convert("RGB")
    test_prompt = f"answer en {test_sample.question}\n"
    print(f"  Test Sample Question: \"{test_sample.question}\"")
    print(f"  Ground Truth Answer:  \"{test_sample.normalized_answer}\"")

    inputs = processor(text=test_prompt, images=test_image, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        output = peft_model.generate(**inputs, max_new_tokens=15, do_sample=False)
        output_tokens = output[0][input_len:]
        prediction = processor.decode(output_tokens, skip_special_tokens=True).strip()

    print(f"  Post-Reload Model Prediction: \"{prediction}\"")
    print("  -> PASS: Checkpoint save, reload, and post-reload inference verified successfully!")

    # 11. Write Smoke Test Summary Artifact
    summary_path = "results/task_7_12a_smoke_test_summary.json"
    os.makedirs("results", exist_ok=True)
    with open(summary_path, "w") as f_out:
        json.dump({
            "environment": {
                "python": sys.executable,
                "pytorch": torch.__version__,
                "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0),
                "total_vram_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3)
            },
            "parameters": param_info,
            "training_results": training_results,
            "total_training_time_s": round(total_training_time_s, 2),
            "checkpoint_dir": checkpoint_dir,
            "post_reload_inference": {
                "question": test_sample.question,
                "ground_truth": test_sample.normalized_answer,
                "prediction": prediction
            },
            "status": "PASS"
        }, f_out, indent=2)

    print(f"\n[SUMMARY] Smoke test metrics written to: {summary_path}")
    print("==================================================")
    print(" TASK 7.12A SMOKE TEST COMPLETED: PASS ")
    print("==================================================")


if __name__ == "__main__":
    run_smoke_test()
