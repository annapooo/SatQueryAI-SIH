import os
import sys
import time
import json
import torch
from PIL import Image

sys.path.insert(0, "backend")
from app.agent.context import AnalysisContext
from app.tools.vqa.tool import VQATool
from app.tools.vqa.model_adapter import PaliGemmaVQAModel

def run_tests():
    print("==================================================", flush=True)
    print(" TASK 7.10A — CUDA RUNTIME VALIDATION AND BENCHMARK", flush=True)
    print("==================================================", flush=True)

    print("Python Executable:", sys.executable, flush=True)
    print("PyTorch Version:", torch.__version__, flush=True)
    print("CUDA Available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        print("VRAM Total (GB):", torch.cuda.get_device_properties(0).total_memory / (1024**3), flush=True)

    # 1. Verify single model load
    print("\n--- Initializing VQATool (Model Singleton Load) ---", flush=True)
    t_start = time.perf_counter()
    tool = VQATool()
    load_time_ms = (time.perf_counter() - t_start) * 1000.0
    print(f"Model Load Time: {load_time_ms:.2f} ms", flush=True)

    if torch.cuda.is_available():
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / (1024**2):.2f} MB", flush=True)
        print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / (1024**2):.2f} MB", flush=True)

    test_queries = [
        {"id": "Test 1", "question": "What is in this image?", "image": "data/test_assets/rs_test_image.png"},
        {"id": "Test 2", "question": "Is there water visible in this image?", "image": "data/test_assets/rs_test_image.png"},
        {"id": "Test 3", "question": "Is this a rural or urban area?", "image": "data/test_assets/rs_test_image.png"},
    ]

    all_results = []

    # Run each test 2 times (Run 1 = warm, Run 2 = steady-state)
    for iteration in [1, 2]:
        iter_name = "Run 1 (Warm)" if iteration == 1 else "Run 2 (Steady State)"
        print(f"\n==================== {iter_name} ====================", flush=True)
        for t in test_queries:
            q = t["question"]
            img = t["image"]
            print(f"\n--- {t['id']} [{iter_name}]: '{q}' ---", flush=True)
            ctx = AnalysisContext.create(query=q, image_paths=[img])
            
            t0 = time.perf_counter()
            import asyncio
            res = asyncio.run(tool.run(ctx))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            meta = res.metadata
            vqa_ms = meta.get("vqa_inference_time_ms", 0.0)
            g_ms = meta.get("grounding_inference_time_ms", 0.0)
            device = meta.get("device", "unknown")
            quant = meta.get("quantization", "unknown")
            boxes = meta.get("boxes", [])

            print(f"Answer: '{res.answer}'", flush=True)
            print(f"Device: {device} | Quantization: {quant}", flush=True)
            print(f"VQA Time: {vqa_ms:.2f} ms | Grounding Time: {g_ms:.2f} ms | Total Pipeline: {elapsed_ms:.2f} ms", flush=True)
            print(f"Boxes Count: {len(boxes)}", flush=True)
            if torch.cuda.is_available():
                print(f"Current GPU Mem Allocated: {torch.cuda.memory_allocated() / (1024**2):.2f} MB", flush=True)

            all_results.append({
                "iteration": iter_name,
                "test_id": t["id"],
                "question": q,
                "answer": res.answer,
                "device": device,
                "quantization": quant,
                "vqa_time_ms": vqa_ms,
                "grounding_time_ms": g_ms,
                "total_time_ms": elapsed_ms,
                "boxes_count": len(boxes),
                "status": "PASS" if device == "cuda" and vqa_ms < 15000 else "FAIL"
            })

    os.makedirs("results", exist_ok=True)
    with open("results/task_7_10a_cuda_benchmark.json", "w") as f:
        json.dump({
            "load_time_ms": load_time_ms,
            "results": all_results,
            "gpu_allocated_mb": torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0,
            "gpu_reserved_mb": torch.cuda.memory_reserved() / (1024**2) if torch.cuda.is_available() else 0,
        }, f, indent=2)

    print("\nAll validation tests complete. Summary written to results/task_7_10a_cuda_benchmark.json", flush=True)

if __name__ == "__main__":
    run_tests()
