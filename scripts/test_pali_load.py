import os
import sys
import gc
import torch
import transformers.modeling_utils as mu

# Disable caching_allocator_warmup which attempts a 2.24 GB contiguous allocation
mu.caching_allocator_warmup = lambda *args, **kwargs: None

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device Name:", torch.cuda.get_device_name(0))
    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"Free VRAM: {free_mem / (1024**2):.1f} MB / {total_mem / (1024**2):.1f} MB")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

model_id = "google/paligemma2-3b-pt-224"
print(f"Loading {model_id} in 4-bit NF4 with warmup disabled...")

gc.collect()
torch.cuda.empty_cache()

model = PaliGemmaForConditionalGeneration.from_pretrained(
    model_id,
    quantization_config=quant_config,
    device_map="auto",
    low_cpu_mem_usage=True
)
model.eval()

print("Model successfully loaded!")
allocated = torch.cuda.memory_allocated() / (1024**2)
reserved = torch.cuda.memory_reserved() / (1024**2)
print(f"Model VRAM Allocated: {allocated:.1f} MB, Reserved: {reserved:.1f} MB")

processor = AutoProcessor.from_pretrained(model_id)
print("Processor loaded!")

# Run dummy inference
from PIL import Image, ImageDraw
img = Image.new("RGB", (224, 224), color=(34, 139, 34))
prompt = "<image>\nanswer en What color is the field?"
inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=10)
    ans = processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
print(f"Inference output: '{ans}'")
print("ALL TESTS PASSED!")
