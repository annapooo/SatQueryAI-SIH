import os
import torch
import json
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig

output_dir = "results/representation_ablation/pairing_validation"
model_id = "google/paligemma2-3b-pt-224"

patch_id = "S2A_MSIL2A_20170613T101031_26_57"
rgb_path = os.path.join(output_dir, f"{patch_id}_natural_rgb.png")
fc_path = os.path.join(output_dir, f"{patch_id}_false_color.png")
swir_path = os.path.join(output_dir, f"{patch_id}_swir.png")

question = "Are there some arable land in the image?"
ground_truth = "yes"
prompt = f"answer en {question}\n"

print("--- STEP 7: PALIGEMMA 2 VQA SMOKE TEST ---")
print(f"Loading PaliGemma 2 checkpoint ({model_id}) in 4-bit NF4...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = PaliGemmaForConditionalGeneration.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_id)

representations = [
    ("Natural RGB (B4/B3/B2)", rgb_path),
    ("False-Color Vegetation (B8/B4/B3)", fc_path),
    ("SWIR Composite (B12/B8A/B4)", swir_path)
]

smoke_test_results = []

for name, img_path in representations:
    print(f"\nEvaluating Representation: {name}")
    img = Image.open(img_path).convert("RGB")
    inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")
    
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    
    prediction = processor.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"  Question:      \"{question}\"")
    print(f"  Ground Truth:  \"{ground_truth}\"")
    print(f"  Prediction:    \"{prediction}\"")
    
    smoke_test_results.append({
        "representation": name,
        "image_file": img_path,
        "question": question,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "inference_success": True
    })

results_path = os.path.join(output_dir, "smoke_test_results.json")
with open(results_path, "w") as f:
    json.dump(smoke_test_results, f, indent=2)

print(f"\nSaved smoke test results to: {results_path}")
