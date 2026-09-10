import os
import sys
import time
import tempfile
import psutil
from PIL import Image
import numpy as np

# Ensure backend root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from app.tools.vqa.config import VQAConfig
from app.tools.vqa.smolvlm_adapter import SmolVLMRemoteSensingVQAModel

def run_benchmark():
    process = psutil.Process(os.getpid())
    ram_initial_mb = process.memory_info().rss / (1024 * 1024)
    print(f"=== SmolVLM-256M-Instruct Benchmark on CPU ===")
    print(f"Initial RAM: {ram_initial_mb:.2f} MB")

    # Create synthetic optical satellite test raster (forest + river patch)
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :] = [34, 139, 34]  # Forest green
    arr[:, 50:78] = [30, 144, 255]  # Water river blue
    test_img = Image.fromarray(arr)
    
    tmp_path = tempfile.mktemp(suffix=".png")
    test_img.save(tmp_path)

    try:
        config = VQAConfig(
            mock_mode=False,
            vqa_backend="smolvlm",
            model_name="HuggingFaceTB/SmolVLM-256M-Instruct",
            device="cpu",
            dtype="float32",
        )
        model = SmolVLMRemoteSensingVQAModel(config)

        # Measure Model Load Time
        print("Loading SmolVLM model weights...")
        t0 = time.perf_counter()
        model.load()
        load_duration_s = time.perf_counter() - t0
        ram_post_load_mb = process.memory_info().rss / (1024 * 1024)
        print(f"Model Load Time: {load_duration_s:.2f} s")
        print(f"RAM after Load: {ram_post_load_mb:.2f} MB (Delta: {ram_post_load_mb - ram_initial_mb:.2f} MB)")

        # Measure Inference Time
        question = "What type of land cover is visible in this image?"
        print(f"Running inference for question: '{question}'...")
        t1 = time.perf_counter()
        result = model.answer(tmp_path, question)
        inf_duration_s = time.perf_counter() - t1
        ram_post_inf_mb = process.memory_info().rss / (1024 * 1024)

        print(f"Inference Time: {inf_duration_s:.2f} s")
        print(f"RAM after Inference: {ram_post_inf_mb:.2f} MB")
        print(f"Generated Answer: {result.get('answer')}")
        print(f"Model Metadata: {result.get('metadata')}")

        # Check Cache Size
        hf_home = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface/hub"))
        model_dir_name = "models--HuggingFaceTB--SmolVLM-256M-Instruct"
        cache_path = os.path.join(hf_home, model_dir_name)
        total_size_mb = 0
        if os.path.exists(cache_path):
            for dirpath, _, filenames in os.walk(cache_path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    total_size_mb += os.path.getsize(fp) / (1024 * 1024)
            print(f"Model Cache / Download Size: {total_size_mb:.2f} MB")
        else:
            print("Model Cache Path not resolved directly.")

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    run_benchmark()
