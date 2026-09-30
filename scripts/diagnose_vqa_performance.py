import os
import sys
import time
import json
import torch
import psutil
from PIL import Image

sys.path.insert(0, "backend")
from app.agent.context import AnalysisContext
from app.agent.router import QueryRouter
from app.agent.registry import tool_registry
from app.agent.aggregator import EvidenceAggregator
from app.agent.trace import ExecutionTrace
from app.tools.vqa.tool import VQATool
from app.tools.vqa.model_adapter import PaliGemmaVQAModel
from app.tools.vqa.grounding import GroundingEngine, classify_spatial_query

def get_system_diagnostics():
    vm = psutil.virtual_memory()
    cuda_avail = torch.cuda.is_available()
    diag = {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_used_percent": vm.percent,
    }
    if cuda_avail:
        diag["gpu_name"] = torch.cuda.get_device_name(0)
        diag["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        diag["cuda_memory_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 2)
        diag["cuda_memory_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024**2), 2)
    else:
        diag["gpu_name"] = "N/A (CPU-only execution)"
        diag["vram_total_gb"] = 0.0
        diag["cuda_memory_allocated_mb"] = 0.0
        diag["cuda_memory_reserved_mb"] = 0.0
    return diag

def trace_single_vqa_request(image_path: str, query: str, run_grounding: bool = True):
    stage_times = {}
    total_start = time.perf_counter()

    # 1. Request Handling / Context creation
    t0 = time.perf_counter()
    ctx = AnalysisContext.create(query=query, image_paths=[image_path])
    router = QueryRouter()
    routing_decision = router.route(ctx)
    tool = tool_registry.get(routing_decision.task)
    stage_times["request_handling_ms"] = (time.perf_counter() - t0) * 1000.0

    # Model Engine reference
    adapter = tool.adapter
    engine = adapter.engine

    # 2. Image Loading
    t0 = time.perf_counter()
    image = Image.open(image_path)
    stage_times["image_loading_ms"] = (time.perf_counter() - t0) * 1000.0

    # 3. Image Preprocessing
    t0 = time.perf_counter()
    image_rgb = image.convert("RGB")
    stage_times["image_preprocessing_ms"] = (time.perf_counter() - t0) * 1000.0

    # 4. Processor / Tokenization
    t0 = time.perf_counter()
    prompt = f"answer en {query}\n"
    inputs_raw = engine.processor(text=prompt, images=image_rgb, return_tensors="pt")
    input_token_count = inputs_raw["input_ids"].shape[-1]
    stage_times["tokenization_ms"] = (time.perf_counter() - t0) * 1000.0

    # 5. Input Device Transfer
    t0 = time.perf_counter()
    inputs = inputs_raw.to(engine.device)
    if torch.cuda.is_available() and engine.device == "cuda":
        torch.cuda.synchronize()
    stage_times["device_transfer_ms"] = (time.perf_counter() - t0) * 1000.0

    # 6. Model Generation (with CUDA sync if applicable)
    t0 = time.perf_counter()
    if torch.cuda.is_available() and engine.device == "cuda":
        torch.cuda.synchronize()
    
    with torch.no_grad():
        output = engine.model.generate(**inputs, max_new_tokens=20, do_sample=False)
    
    if torch.cuda.is_available() and engine.device == "cuda":
        torch.cuda.synchronize()
    gen_time_ms = (time.perf_counter() - t0) * 1000.0
    stage_times["model_generate_ms"] = gen_time_ms

    # 7. Output Decoding
    t0 = time.perf_counter()
    output_tokens = output[0][input_token_count:]
    answer = engine.processor.decode(output_tokens, skip_special_tokens=True).strip()
    generated_token_count = len(output_tokens)
    stage_times["decoding_ms"] = (time.perf_counter() - t0) * 1000.0

    # 8. Grounding (if enabled)
    boxes = []
    g_model = "none"
    if run_grounding:
        t0 = time.perf_counter()
        is_spatial, target_entity = classify_spatial_query(query)
        if is_spatial:
            boxes, g_ms, g_model = GroundingEngine.detect(image_path, target_entity)
            stage_times["grounding_ms"] = g_ms
        else:
            stage_times["grounding_ms"] = 0.0
    else:
        stage_times["grounding_ms"] = 0.0

    # 9. Response Construction / Aggregation
    t0 = time.perf_counter()
    from app.tools.base import ToolResult
    tool_result = ToolResult(
        tool=tool.name,
        status="success",
        answer=answer,
        confidence=0.95,
        structured_output={"boxes": boxes, "vqa_ms": gen_time_ms},
        metadata={"model": engine.model_id, "device": engine.device, "quantization": engine.quantization}
    )
    trace = ExecutionTrace(session_id=ctx.request_id)
    response_payload = EvidenceAggregator.aggregate(ctx, tool_result, routing_decision, trace)
    stage_times["response_construction_ms"] = (time.perf_counter() - t0) * 1000.0

    total_time_ms = (time.perf_counter() - total_start) * 1000.0
    stage_times["total_ms"] = total_time_ms

    return {
        "answer": answer,
        "boxes": boxes,
        "grounding_model": g_model,
        "input_token_count": input_token_count,
        "generated_token_count": generated_token_count,
        "model_device": str(engine.device),
        "quantization": engine.quantization,
        "stage_times": stage_times,
    }

if __name__ == "__main__":
    print("=== RUNNING VQA PERFORMANCE REGRESSION DIAGNOSIS ===", flush=True)
    diag = get_system_diagnostics()
    print("System Diagnostics:", json.dumps(diag, indent=2), flush=True)

    img_path = "data/test_assets/rs_test_image.png"
    query = "Where are the buildings?"

    print("\n--- Measuring Startup Model Load Time ---", flush=True)
    t_load = time.perf_counter()
    engine = PaliGemmaVQAModel()
    model_load_ms = (time.perf_counter() - t_load) * 1000.0
    print(f"Model Startup Load Time: {model_load_ms:.2f} ms", flush=True)
    print(f"Model Device: {engine.device}, Quantization: {engine.quantization}", flush=True)

    # ----------------------------------------------------
    # TEST A: VQA ONLY (3 Runs)
    # ----------------------------------------------------
    print("\n--- TEST A: VQA ONLY (3 Runs) ---", flush=True)
    vqa_only_runs = []
    for i in range(1, 4):
        print(f"Run {i} (VQA only)...", flush=True)
        res = trace_single_vqa_request(img_path, query, run_grounding=False)
        vqa_only_runs.append(res)
        print(f"Run {i} Answer: '{res['answer']}', Total: {res['stage_times']['total_ms']:.2f} ms, Generate: {res['stage_times']['model_generate_ms']:.2f} ms", flush=True)

    # ----------------------------------------------------
    # TEST B: VQA + GROUNDING (3 Runs)
    # ----------------------------------------------------
    print("\n--- TEST B: VQA + GROUNDING (3 Runs) ---", flush=True)
    vqa_grounding_runs = []
    for i in range(1, 4):
        print(f"Run {i} (VQA + Grounding)...", flush=True)
        res = trace_single_vqa_request(img_path, query, run_grounding=True)
        vqa_grounding_runs.append(res)
        print(f"Run {i} Answer: '{res['answer']}', Boxes: {len(res['boxes'])}, Total: {res['stage_times']['total_ms']:.2f} ms, VQA Gen: {res['stage_times']['model_generate_ms']:.2f} ms, Grounding: {res['stage_times']['grounding_ms']:.2f} ms", flush=True)

    summary = {
        "diagnostics": diag,
        "model_load_ms": model_load_ms,
        "vqa_only_runs": vqa_only_runs,
        "vqa_grounding_runs": vqa_grounding_runs,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/vqa_performance_diagnosis_data.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nDiagnostic complete. Data written to results/vqa_performance_diagnosis_data.json", flush=True)
