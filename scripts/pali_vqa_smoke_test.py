import os
import sys
import time
import psutil
from PIL import Image, ImageDraw

import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
import peft

def get_ram_usage_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def get_vram_usage_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0

def create_normal_test_image():
    # Create a 224x224 RGB image: blue sky top, green grass bottom, red ball in middle
    img = Image.new("RGB", (224, 224), color=(135, 206, 235)) # Sky blue
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 140, 224, 224], fill=(34, 139, 34)) # Forest green grass
    draw.ellipse([80, 80, 140, 140], fill=(255, 0, 0)) # Red ball
    os.makedirs("data/test_assets", exist_ok=True)
    img_path = "data/test_assets/normal_test_image.png"
    img.save(img_path)
    return img_path

def create_rs_test_image():
    # Create a 224x224 remote-sensing style RGB image: green fields, blue river, gray road
    img = Image.new("RGB", (224, 224), color=(34, 139, 34)) # Green field
    draw = ImageDraw.Draw(img)
    # Blue river curve
    draw.line([(0, 50), (80, 100), (150, 180), (224, 224)], fill=(30, 144, 255), width=25)
    # Gray road crossing
    draw.line([(0, 180), (224, 40)], fill=(128, 128, 128), width=10)
    os.makedirs("data/test_assets", exist_ok=True)
    img_path = "data/test_assets/rs_test_image.png"
    img.save(img_path)
    return img_path

def main():
    print("==================================================", flush=True)
    print(" PALIGEMMA 2 ISOLATED VQA RUNTIME VALIDATION TEST ", flush=True)
    print("==================================================", flush=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    print(f"PyTorch Version: {torch.__version__}", flush=True)
    print(f"CUDA Available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"GPU VRAM Total: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB", flush=True)
    
    SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
    model_id = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "model-00001-of-00002.safetensors")) else "google/paligemma2-3b-pt-224"
    print(f"\nLoading Model from: {model_id}", flush=True)
    start_time = time.time()
    
    try:
        processor = AutoProcessor.from_pretrained(model_id)
        
        if device == "cuda":
            print("Using 4-bit NF4 Quantization for 4GB VRAM GPU compatibility...", flush=True)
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
            print("Using bfloat16 for CPU execution...", flush=True)
            dtype = torch.bfloat16
            model = PaliGemmaForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                low_cpu_mem_usage=True
            ).to(device)
            
        model.eval()
        
        load_time = time.time() - start_time
        print(f"Model loaded successfully in {load_time:.2f} seconds.", flush=True)
        print(f"Model Class: {model.__class__.__name__}", flush=True)
        print(f"Model Dtype: {next(model.parameters()).dtype}", flush=True)
        
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Total Parameters: {param_count:,} ({param_count/1e9:.2f}B)", flush=True)
        print(f"RAM Usage: {get_ram_usage_mb():.2f} MB", flush=True)
        if device == "cuda":
            print(f"VRAM Usage: {get_vram_usage_mb():.2f} MB", flush=True)
            
    except Exception as e:
        print(f"ERROR: Model loading failed with exception: {e}", flush=True)
        sys.exit(1)

    # --------------------------------------------------
    # 1. NORMAL IMAGE VQA TEST
    # --------------------------------------------------
    print("\n--------------------------------------------------", flush=True)
    print(" 1. NORMAL IMAGE GENUINE VQA TEST ", flush=True)
    print("--------------------------------------------------", flush=True)
    normal_img_path = create_normal_test_image()
    normal_image = Image.open(normal_img_path).convert("RGB")
    
    questions = [
        "What is in this image?",
        "What color is the object in the middle of the image?"
    ]
    
    for idx, q in enumerate(questions, 1):
        prompt = f"<image>\nanswer en {q}"
        inputs = processor(text=prompt, images=normal_image, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[-1]
        
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
            output_tokens = output[0][input_len:]
            answer = processor.decode(output_tokens, skip_special_tokens=True).strip()
            
        print(f"\n[Normal Test Q{idx}]", flush=True)
        print(f"QUESTION:\n{q}", flush=True)
        print(f"ANSWER:\n{answer}", flush=True)

    # --------------------------------------------------
    # 2. REMOTE SENSING SMOKE TEST
    # --------------------------------------------------
    print("\n--------------------------------------------------", flush=True)
    print(" 2. REMOTE-SENSING SMOKE TEST ", flush=True)
    print("--------------------------------------------------", flush=True)
    rs_img_path = create_rs_test_image()
    rs_image = Image.open(rs_img_path).convert("RGB")
    
    rs_questions = [
        "What is visible in this image?",
        "Is there water visible in this image?"
    ]
    
    for idx, q in enumerate(rs_questions, 1):
        prompt = f"<image>\nanswer en {q}"
        inputs = processor(text=prompt, images=rs_image, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[-1]
        
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
            output_tokens = output[0][input_len:]
            answer = processor.decode(output_tokens, skip_special_tokens=True).strip()
            
        print(f"\n[RS Smoke Test Q{idx}]", flush=True)
        print(f"QUESTION:\n{q}", flush=True)
        print(f"ANSWER:\n{answer}", flush=True)

    # --------------------------------------------------
    # 3. LoRA / PEFT FEASIBILITY CHECK
    # --------------------------------------------------
    print("\n--------------------------------------------------", flush=True)
    print(" 3. LoRA / PEFT ARCHITECTURE INSPECTION ", flush=True)
    print("--------------------------------------------------", flush=True)
    vision_tower = getattr(model, "vision_tower", None)
    language_model = getattr(model, "language_model", None)
    print(f"Vision Tower exposed: {vision_tower is not None} ({vision_tower.__class__.__name__ if vision_tower else 'N/A'})", flush=True)
    print(f"Language Model exposed: {language_model is not None} ({language_model.__class__.__name__ if language_model else 'N/A'})", flush=True)
    
    # Check linear modules targetable by LoRA
    linear_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            parts = name.split(".")
            linear_module_names.add(parts[-1])
            
    print(f"Linear module target names found: {sorted(list(linear_module_names))}", flush=True)
    
    try:
        peft_config = peft.LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        peft_model = peft.get_peft_model(model, peft_config)
        trainable_params, all_param = peft_model.get_nb_trainable_parameters()
        print(f"PEFT LoraConfig wrap successful!", flush=True)
        print(f"Trainable params: {trainable_params:,} / {all_param:,} ({100 * trainable_params / all_param:.2f}%)", flush=True)
    except Exception as peft_err:
        print(f"PEFT check notice: {peft_err}", flush=True)

if __name__ == "__main__":
    main()
