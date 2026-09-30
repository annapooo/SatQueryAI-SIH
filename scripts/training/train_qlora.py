"""
SatQuery AI - PaliGemma 2 QLoRA Training Entrypoint
"""

import os
import sys
import argparse
import logging
import torch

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s - %(message)s"
)
logger = logging.getLogger("qlora_trainer")


def parse_args():
    parser = argparse.ArgumentParser(description="PaliGemma 2 QLoRA Training Entrypoint")
    parser.add_argument(
        "--config",
        type=str,
        default="backend/app/models/adaptation/config_qlora.yaml",
        help="Path to training configuration YAML"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform configuration and data gate validation without launching model training"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max training steps for smoke testing"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("==================================================")
    logger.info(" PALIGEMMA 2 QLoRA TRAINING PIPELINE ")
    logger.info("==================================================")

    # 1. Load configuration
    if not os.path.exists(args.config):
        logger.error(f"Configuration file not found: {args.config}")
        sys.exit(1)

    config = QLoRAConfig.from_yaml(args.config)
    if args.max_steps is not None:
        config.max_steps = args.max_steps

    logger.info(f"Loaded config from: {args.config}")
    logger.info(f"Target Base Model: {config.model_name_or_path}")
    logger.info(f"Quantization: 4-bit {config.bnb_4bit_quant_type} ({config.bnb_4bit_compute_dtype})")
    logger.info(f"LoRA Target Modules: {config.target_modules}")

    # 2. DATA TRAINING GATE CHECK
    logger.info("\n--- STEP 1: DATA TRAINING GATE CHECK ---")
    train_manifest = config.train_manifest
    val_manifest = config.validation_manifest

    if not os.path.exists(train_manifest):
        logger.warning(f"[DATA GATE] Training manifest not found: {train_manifest}")
        logger.warning("[DATA GATE] Legitimate training partition is not currently available locally.")
        logger.warning("[DATA GATE] Training HALTED to strictly prevent training on validation/test splits.")
        logger.info(f"[DATA GATE] Current evaluation split preserved: {val_manifest}")
        if args.dry_run:
            logger.info("[DRY RUN] Data gate check passed successfully (halt condition enforced).")
            return
        sys.exit(0)

    # 3. LEAKAGE CHECK
    logger.info("\n--- STEP 2: DATA LEAKAGE CHECK ---")
    if os.path.exists(val_manifest):
        is_clean, err = verify_data_leakage(train_manifest, val_manifest)
        if not is_clean:
            logger.error(f"[DATA LEAKAGE] Violation detected: {err}")
            sys.exit(1)
        logger.info("[DATA LEAKAGE] PASS: Zero overlap between training and validation samples/patches.")

    # 4. DATASET INITIALIZATION
    logger.info("\n--- STEP 3: DATASET INITIALIZATION ---")
    try:
        train_dataset = RSVQADataset(train_manifest, expected_split="train")
        logger.info(f"Loaded {len(train_dataset)} legitimate training samples.")
    except Exception as e:
        logger.error(f"Failed to load training dataset: {e}")
        sys.exit(1)

    if args.dry_run:
        logger.info("\n[DRY RUN] Dry run completed successfully with zero errors.")
        return


if __name__ == "__main__":
    main()
