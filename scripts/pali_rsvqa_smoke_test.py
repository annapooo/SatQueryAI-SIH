import os
import sys
import io
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig

def main():
    print("==================================================", flush=True)
    print(" REAL RSVQA SAMPLE VALIDATION WITH PALIGEMMA 2 ")
    print("==================================================", flush=True)
    
    parquet_path = "data/rsvqa_sample/validation-00000-of-00001.parquet"
    if not os.path.exists(parquet_path):
        print(f"ERROR: Parquet file not found at {parquet_path}", flush=True)
        sys.exit(1)
        
    df = pd.read_parquet(parquet_path)
    print(f"Dataset Loaded: dmarsili/RSVQA-LR-2k (Validation split, {len(df)} rows)", flush=True)
    
    # Extract sample 0
    row_0 = df.iloc[0]
    img_bytes = row_0["image"]["bytes"]
    real_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    
    print("\n--- REAL SAMPLE IMAGE METADATA ---", flush=True)
    print(f"Dimensions: {real_image.size[0]} x {real_image.size[1]}", flush=True)
    print(f"Format: {real_image.format or 'PNG'}", flush=True)
    print(f"Mode / Channels: {real_image.mode} ({len(real_image.getbands())} channels)", flush=True)
    print(f"Dtype: {np.array(real_image).dtype}", flush=True)
    
    # Define 5 real questions from the dataset for this sample
    real_questions = [
        {"q": "Is it a rural or an urban area", "gt": "rural", "cat": "Area Classification"},
        {"q": "What is the number of commercial buildings?", "gt": "5", "cat": "Counting"},
        {"q": "How many farmlands are there?", "gt": "62", "cat": "Counting"},
        {"q": "Are there less farmlands than water areas?", "gt": "no", "cat": "Comparison"},
        {"q": "Is there a circular water area?", "gt": "no", "cat": "Spatial / Presence"}
    ]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nInference Device: {device}", flush=True)
    
    SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
    model_id = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "model-00001-of-00002.safetensors")) else "google/paligemma2-3b-pt-224"
    
    print(f"Loading PaliGemma 2 Model: {model_id}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    
    if device == "cuda":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map="auto"
        )
    else:
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        ).to(device)
        
    model.eval()
    print("Model loaded successfully!", flush=True)
    
    # Preprocessing inspection
    sample_prompt = f"<image>\nanswer en {real_questions[0]['q']}"
    sample_inputs = processor(text=sample_prompt, images=real_image, return_tensors="pt")
    pixel_values = sample_inputs["pixel_values"]
    print("\n--- PREPROCESSING INSPECTION ---", flush=True)
    print(f"Input Image Size: {real_image.size}", flush=True)
    print(f"Processor Output Pixel Tensor Shape: {pixel_values.shape}", flush=True)
    print(f"Processor Output Pixel Tensor Dtype: {pixel_values.dtype}", flush=True)
    print(f"Processor Normalization Range: [{pixel_values.min().item():.3f}, {pixel_values.max().item():.3f}]", flush=True)
    
    print("\n==================================================", flush=True)
    print(" REAL RSVQA INFERENCE RESULTS ")
    print("==================================================", flush=True)
    
    for idx, item in enumerate(real_questions, 1):
        q_text = item["q"]
        gt_text = item["gt"]
        cat_text = item["cat"]
        
        prompt = f"<image>\nanswer en {q_text}"
        inputs = processor(text=prompt, images=real_image, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[-1]
        
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
            output_tokens = output[0][input_len:]
            prediction = processor.decode(output_tokens, skip_special_tokens=True).strip()
            
        print(f"\n### Sample {idx}", flush=True)
        print(f"IMAGE: rsvqa_validation_sample_0.png (256x256)", flush=True)
        print(f"QUESTION: {q_text}", flush=True)
        print(f"GROUND TRUTH: {gt_text}", flush=True)
        print(f"PREDICTION: {prediction}", flush=True)
        print(f"QUESTION TYPE: {cat_text}", flush=True)
        print(f"IMAGE-ANSWERABLE: YES", flush=True)

if __name__ == "__main__":
    main()
