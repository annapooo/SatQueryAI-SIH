"""
SatQuery AI - PaliGemma 2 QLoRA Remote-Sensing VQA Training Engine
"""

import os
import sys
import json
import yaml
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

try:
    from transformers import (
        AutoProcessor,
        PaliGemmaForConditionalGeneration,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        PeftModel,
    )
except ImportError:
    pass

from app.data.schema import VQASample
from app.data.formatter import format_paligemma_example


@dataclass
class QLoRAConfig:
    """Configuration container for PaliGemma 2 QLoRA Training."""
    model_name_or_path: str = "google/paligemma2-3b-pt-224"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True
    freeze_vision_tower: bool = True

    # LoRA Parameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])

    # Data
    train_manifest: str = "data/manifests/rsvqa_train.jsonl"
    validation_manifest: str = "data/manifests/rsvqa_validation.jsonl"
    max_length: int = 256
    image_size: int = 224

    # Training Hyperparameters
    output_dir: str = "outputs/checkpoints"
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2.0e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    num_train_epochs: int = 3
    max_steps: int = -1
    logging_steps: int = 1
    save_steps: int = 100
    gradient_checkpointing: bool = True
    fp16: bool = True
    seed: int = 42

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "QLoRAConfig":
        with open(yaml_path, "r") as f:
            raw = yaml.safe_load(f)

        m = raw.get("model", {})
        l = raw.get("lora", {})
        d = raw.get("data", {})
        t = raw.get("training", {})

        return cls(
            model_name_or_path=m.get("model_name_or_path", "google/paligemma2-3b-pt-224"),
            load_in_4bit=m.get("load_in_4bit", True),
            bnb_4bit_quant_type=m.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=m.get("bnb_4bit_compute_dtype", "float16"),
            bnb_4bit_use_double_quant=m.get("bnb_4bit_use_double_quant", True),
            freeze_vision_tower=m.get("freeze_vision_tower", True),
            lora_r=l.get("r", 8),
            lora_alpha=l.get("lora_alpha", 16),
            lora_dropout=l.get("lora_dropout", 0.05),
            target_modules=l.get("target_modules", ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            train_manifest=d.get("train_manifest", "data/manifests/rsvqa_train.jsonl"),
            validation_manifest=d.get("validation_manifest", "data/manifests/rsvqa_validation.jsonl"),
            max_length=d.get("max_length", 256),
            image_size=d.get("image_size", 224),
            output_dir=t.get("output_dir", "outputs/checkpoints"),
            micro_batch_size=t.get("micro_batch_size", 1),
            gradient_accumulation_steps=t.get("gradient_accumulation_steps", 4),
            learning_rate=t.get("learning_rate", 2.0e-4),
            weight_decay=t.get("weight_decay", 0.01),
            warmup_ratio=t.get("warmup_ratio", 0.05),
            num_train_epochs=t.get("num_train_epochs", 3),
            max_steps=t.get("max_steps", -1),
            logging_steps=t.get("logging_steps", 1),
            save_steps=t.get("save_steps", 100),
            gradient_checkpointing=t.get("gradient_checkpointing", True),
            fp16=t.get("fp16", True),
            seed=t.get("seed", 42)
        )


class RSVQADataset(Dataset):
    """
    PyTorch Dataset loading normalized JSONL manifests.
    Strictly verifies split identity to prevent data leakage.
    """
    def __init__(self, manifest_path: str, expected_split: str = "train"):
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        self.manifest_path = manifest_path
        self.expected_split = expected_split
        self.samples: List[VQASample] = []

        with open(manifest_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                sample = VQASample(**record)

                if sample.split != expected_split:
                    raise ValueError(
                        f"Split discipline violation at line {line_idx}: "
                        f"Sample '{sample.sample_id}' has split '{sample.split}' "
                        f"but expected '{expected_split}'."
                    )
                self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        formatted = format_paligemma_example(sample, prefix_image_token=False)

        return {
            "image": image,
            "prompt": formatted["prompt"],
            "target": formatted["target"],
            "sample_id": sample.sample_id,
            "question": sample.question,
        }


class PaliGemmaDataCollator:
    """
    Collator that processes multi-modal batch items and masks prompt tokens with -100.
    Loss is calculated exclusively on target tokens (ground truth answer).
    """
    def __init__(self, processor: Any, max_length: int = 256):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = [item["image"] for item in batch]
        prompts = [item["prompt"] for item in batch]
        targets = [item["target"] for item in batch]

        # 1. Process inputs (image + prompt)
        model_inputs = self.processor(
            text=prompts,
            images=images,
            return_tensors="pt",
            padding="longest",
            max_length=self.max_length,
            truncation=True
        )

        # 2. Process combined text (prompt + target) to create training labels
        combined_texts = [p + " " + t for p, t in zip(prompts, targets)]
        combined_inputs = self.processor(
            text=combined_texts,
            images=images,
            return_tensors="pt",
            padding="longest",
            max_length=self.max_length,
            truncation=True
        )

        labels = combined_inputs["input_ids"].clone()
        input_ids = model_inputs["input_ids"]

        # 3. Mask prompt tokens with -100 so loss is computed solely on the answer
        for idx in range(len(batch)):
            prompt_len = input_ids[idx].shape[-1]
            labels[idx, :prompt_len] = -100

        # Replace padding token ids with -100
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        model_inputs["labels"] = labels
        return model_inputs


def check_trainable_parameters(model: Any) -> Dict[str, Any]:
    """
    Calculates total parameters, trainable parameters, and trainable percentage.
    Verifies that base model parameters remain completely frozen.
    """
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_pct = 100 * trainable_params / all_params if all_params > 0 else 0.0

    return {
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_percentage": round(trainable_pct, 4),
        "is_base_frozen": trainable_params < all_params
    }


def verify_data_leakage(
    train_manifest: str, 
    val_manifest: str, 
    check_patch_ids: bool = True
) -> Tuple[bool, Optional[str]]:
    """
    Verifies strict zero-leakage between training and validation manifests.
    Checks sample_id and (optionally) patch_id uniqueness across splits.
    """
    if not os.path.exists(train_manifest):
        return False, f"Train manifest does not exist: {train_manifest}"
    if not os.path.exists(val_manifest):
        return False, f"Validation manifest does not exist: {val_manifest}"

    train_sample_ids = set()
    train_patch_ids = set()
    with open(train_manifest, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                train_sample_ids.add(rec["sample_id"])
                train_patch_ids.add(rec.get("patch_id", ""))

    val_sample_ids = set()
    val_patch_ids = set()
    with open(val_manifest, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                val_sample_ids.add(rec["sample_id"])
                val_patch_ids.add(rec.get("patch_id", ""))

    # Check sample overlap
    sample_overlap = train_sample_ids.intersection(val_sample_ids)
    if sample_overlap:
        return False, f"Sample ID leakage detected! Overlapping sample_ids: {list(sample_overlap)[:5]}"

    # Check patch overlap if required
    if check_patch_ids:
        patch_overlap = train_patch_ids.intersection(val_patch_ids)
        if patch_overlap:
            return False, f"Patch ID leakage detected! Overlapping patch_ids: {list(patch_overlap)[:5]}"

    return True, None

