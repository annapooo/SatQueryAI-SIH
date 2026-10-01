"""
SatQuery AI - Task 7.15B Preflight Validation Test
Verifies real forward pass, loss calculation, backward gradient flow, and parameter updates.
"""

import os
import sys
import gc
import json
import torch
import transformers.modeling_utils as mu
mu.caching_allocator_warmup = lambda *args, **kwargs: None

from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from scripts.training.run_bigearthnet_adaptation_experiment import MODEL_ID

def run_preflight():
    print("=" * 80)
    print("TASK 7.15B PREFLIGHT VALIDATION TEST")
    print("=" * 80)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    print("Loading base model in 4-bit...")
    gc.collect()
    torch.cuda.empty_cache()

    base_model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # Freeze vision tower explicitly
    if hasattr(base_model, "vision_tower"):
        for param in base_model.vision_tower.parameters():
            param.requires_grad = False

    # Enable gradient checkpointing to save ~1 GB activation memory during backward pass
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=r".*language_model.*(q_proj|v_proj)",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    peft_model = get_peft_model(base_model, lora_config)
    peft_model.train()

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in peft_model.parameters())
    print(f"Trainable Parameters: {trainable_count:,} / {total_count:,} ({trainable_count/total_count*100:.4f}%)")
    assert trainable_count > 0, "No trainable parameters found!"

    # Load 1 training sample
    with open("data/manifests/bigearthnet_adaptation_train.jsonl", "r", encoding="utf-8") as f:
        sample = json.loads(f.readline())

    with Image.open(sample["image_path"]) as im:
        rgb_img = im.convert("RGB")

    prompt = "<image>caption en"
    suffix = sample["caption"]

    inputs = processor(text=prompt, images=rgb_img, suffix=suffix, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

    # Select target parameter to monitor
    monitored_param_name = None
    monitored_param = None
    for name, param in peft_model.named_parameters():
        if "lora_B" in name and param.requires_grad:
            monitored_param_name = name
            monitored_param = param
            break

    if monitored_param is None:
        for name, param in peft_model.named_parameters():
            if param.requires_grad:
                monitored_param_name = name
                monitored_param = param
                break

    initial_norm = monitored_param.data.norm().item()
    initial_sample_weight = monitored_param.data.flatten()[:5].clone()
    print(f"Monitored Parameter: {monitored_param_name}")
    print(f"Initial Weight Norm: {initial_norm:.6f}")
    print(f"Initial 5 weights:   {initial_sample_weight.tolist()}")

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=2e-4)
    optimizer.zero_grad()

    # Forward pass with labels=None so transformers does not allocate 319MB full float32 logit tensor
    outputs = peft_model(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        attention_mask=inputs.get("attention_mask", None)
    )

    logits = outputs.logits
    shift_logits = logits[:, :-1, :]
    shift_labels = inputs["labels"][:, 1:]

    # Mask only the active target tokens (where label != -100)
    active_mask = (shift_labels != -100)
    active_logits = shift_logits[active_mask] # Shape: [N_target_tokens, 257216]
    active_labels = shift_labels[active_mask]

    print(f"Active target tokens for loss: {active_labels.shape[0]} tokens")
    real_loss = torch.nn.functional.cross_entropy(active_logits.float(), active_labels)
    print(f"Real Loss returned from forward pass: {real_loss.item():.4f}")
    assert not torch.isnan(real_loss), "Loss is NaN!"
    assert real_loss.requires_grad, "Loss does not require grad!"

    # Backward pass
    real_loss.backward()
    grad_norm = monitored_param.grad.norm().item() if monitored_param.grad is not None else 0.0
    print(f"Gradient Norm on {monitored_param_name}: {grad_norm:.6f}")
    assert grad_norm > 0, "Gradient is zero!"

    # Optimizer step
    optimizer.step()
    optimizer.zero_grad()

    updated_norm = monitored_param.data.norm().item()
    updated_sample_weight = monitored_param.data.flatten()[:5].clone()
    print(f"Updated Weight Norm: {updated_norm:.6f}")
    print(f"Updated 5 weights:   {updated_sample_weight.tolist()}")

    delta_norm = (updated_sample_weight - initial_sample_weight).abs().sum().item()
    print(f"Weight Delta Sum:    {delta_norm:.6f}")
    assert delta_norm > 0, "Weight did not change after optimizer step!"

    print("\n" + "=" * 80)
    print("PREFLIGHT PASSED: Real forward, loss, backward, and weight updates 100% verified!")
    print("=" * 80)

if __name__ == "__main__":
    run_preflight()
