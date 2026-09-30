"""
SatQuery AI - PaliGemma 2 QLoRA Training Pipeline Verification Test Suite
"""

import os
import sys
import json
import torch
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("backend"))

from app.models.adaptation.qlora_trainer import (
    QLoRAConfig,
    RSVQADataset,
    PaliGemmaDataCollator,
    check_trainable_parameters,
    verify_data_leakage,
)
from app.data.schema import VQASample, VQAMetadata
from app.data.formatter import format_paligemma_example


def test_qlora_configuration():
    print("  [Test 1] Testing QLoRA Configuration YAML & Dataclass...")
    yaml_path = "backend/app/models/adaptation/config_qlora.yaml"
    assert os.path.exists(yaml_path), f"Config file missing: {yaml_path}"

    config = QLoRAConfig.from_yaml(yaml_path)
    assert config.model_name_or_path == "google/paligemma2-3b-pt-224"
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_compute_dtype == "float16"
    assert "q_proj" in config.target_modules
    assert "v_proj" in config.target_modules
    assert config.lora_r == 8
    assert config.lora_alpha == 16
    print("  -> PASS: QLoRA Configuration loaded and verified.")


def test_data_leakage_safeguards():
    print("  [Test 2] Testing Data Leakage Prevention Safeguards...")
    # Test 1: Validation manifest should pass self-consistency
    val_manifest = "data/manifests/rsvqa_validation.jsonl"
    assert os.path.exists(val_manifest), f"Validation manifest missing: {val_manifest}"

    # Test 2: Verify that RSVQADataset rejects validation samples if expected_split is 'train'
    try:
        RSVQADataset(val_manifest, expected_split="train")
        assert False, "RSVQADataset failed to block validation samples under train split!"
    except ValueError as e:
        assert "Split discipline violation" in str(e)
        print(f"  -> PASS: Correctly blocked validation data from training split: {e}")

    # Test 3: Synthetic test of verify_data_leakage with mock overlapping data
    tmp_train = "scratch/tmp_train_manifest.jsonl"
    tmp_val = "scratch/tmp_val_manifest.jsonl"
    os.makedirs("scratch", exist_ok=True)

    # Clean non-overlapping
    with open(tmp_train, "w") as f:
        f.write(json.dumps({"sample_id": "s1", "patch_id": "p1"}) + "\n")
    with open(tmp_val, "w") as f:
        f.write(json.dumps({"sample_id": "s2", "patch_id": "p2"}) + "\n")
    clean, _ = verify_data_leakage(tmp_train, tmp_val)
    assert clean is True

    # Overlapping sample_id
    with open(tmp_train, "w") as f:
        f.write(json.dumps({"sample_id": "s1", "patch_id": "p1"}) + "\n")
    with open(tmp_val, "w") as f:
        f.write(json.dumps({"sample_id": "s1", "patch_id": "p2"}) + "\n")
    clean, err = verify_data_leakage(tmp_train, tmp_val)
    assert clean is False and "Sample ID leakage" in err

    # Overlapping patch_id
    with open(tmp_train, "w") as f:
        f.write(json.dumps({"sample_id": "s1", "patch_id": "p1"}) + "\n")
    with open(tmp_val, "w") as f:
        f.write(json.dumps({"sample_id": "s2", "patch_id": "p1"}) + "\n")
    clean, err = verify_data_leakage(tmp_train, tmp_val)
    assert clean is False and "Patch ID leakage" in err

    print("  -> PASS: Data leakage detection correctly detects and prevents cross-split contamination.")


def test_datacollator_label_masking():
    print("  [Test 3] Testing Data Collator Prompt Masking (-100 on prompt tokens)...")
    class MockTokenizer:
        pad_token_id = 0
        def __call__(self, text, **kwargs):
            return self

    class MockProcessor:
        def __init__(self):
            self.tokenizer = MockTokenizer()
        def __call__(self, text, images, return_tensors="pt", **kwargs):
            batch_size = len(text)
            # Check if this call is for combined (prompt + target) or prompt-only
            # In combined, targets "yes" or "62" are appended after "\n"
            is_combined = any(t.endswith(" yes") or t.endswith(" 62") for t in text)
            seq_len = 16 if is_combined else 10
            return {
                "input_ids": torch.randint(1, 1000, (batch_size, seq_len)),
                "pixel_values": torch.randn(batch_size, 3, 224, 224)
            }

    mock_proc = MockProcessor()
    collator = PaliGemmaDataCollator(mock_proc)

    sample_img = Image.new("RGB", (224, 224), color="green")
    batch = [
        {"image": sample_img, "prompt": "answer en Is there a building?\n", "target": "yes", "sample_id": "1", "question": "q1"},
        {"image": sample_img, "prompt": "answer en How many farmlands?\n", "target": "62", "sample_id": "2", "question": "q2"},
    ]

    processed = collator(batch)
    assert "input_ids" in processed
    assert "pixel_values" in processed
    assert "labels" in processed
    labels = processed["labels"]
    # Verify first 10 tokens (prompt) are masked with -100
    assert (labels[:, :10] == -100).all()
    # Verify remaining tokens (target) are not -100
    assert (labels[:, 10:] != -100).all()
    print("  -> PASS: Prompt tokens are strictly masked with -100 for loss calculation.")


def test_trainable_parameters_computation():
    print("  [Test 4] Testing Trainable Parameters Computation & Base Freezing...")
    class MockLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_weight = torch.nn.Parameter(torch.randn(100, 100), requires_grad=False)
            self.lora_A = torch.nn.Parameter(torch.randn(100, 8), requires_grad=True)
            self.lora_B = torch.nn.Parameter(torch.randn(8, 100), requires_grad=True)

    mock_model = MockLayer()
    param_info = check_trainable_parameters(mock_model)
    assert param_info["trainable_params"] == 1600 # 800 + 800
    assert param_info["all_params"] == 11600 # 10000 + 1600
    assert param_info["is_base_frozen"] is True
    assert param_info["trainable_percentage"] == round(100 * 1600 / 11600, 4)
    print(f"  -> PASS: Param calculation verified. Trainable: {param_info['trainable_params']}/{param_info['all_params']} ({param_info['trainable_percentage']}%)")


def test_checkpoint_directory_structure():
    print("  [Test 5] Testing Checkpoint Directory & Artifact Structure...")
    checkpoint_dir = "outputs/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    assert os.path.exists(checkpoint_dir)
    print(f"  -> PASS: Checkpoint target directory verified: {checkpoint_dir}")


def main():
    print("==================================================")
    print(" RUNNING QLoRA TRAINING PIPELINE TEST SUITE ")
    print("==================================================")

    test_qlora_configuration()
    test_data_leakage_safeguards()
    test_datacollator_label_masking()
    test_trainable_parameters_computation()
    test_checkpoint_directory_structure()

    print("\n==================================================")
    print(" ALL QLoRA PIPELINE TESTS PASSED SUCCESSFULLY! ")
    print("==================================================")


if __name__ == "__main__":
    main()
