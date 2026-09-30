import requests
import json
import time

API_URL = "http://127.0.0.1:8000/api/v1/analyze/upload"

tests = [
    {
        "id": "TEST 1",
        "image": "data/test_assets/normal_test_image.png",
        "type": "Normal RGB Image",
        "question": "What is in this image?"
    },
    {
        "id": "TEST 2",
        "image": "data/test_assets/rs_test_image.png",
        "type": "Satellite RS Image",
        "question": "Is there water visible in this image?"
    },
    {
        "id": "TEST 3",
        "image": "data/test_assets/rs_test_image.png",
        "type": "Satellite RS Image",
        "question": "Is this a rural or urban area?"
    }
]

print("==================================================")
print(" SATQUERY APP VQA REAL INFERENCE INTEGRATION TEST ")
print("==================================================\n")

results = []

for t in tests:
    print(f"--- Running {t['id']}: '{t['question']}' ({t['type']}) ---")
    start = time.perf_counter()
    with open(t["image"], "rb") as f:
        files = [("files", (t["image"], f, "image/png"))]
        data = {"query": t["question"]}
        response = requests.post(API_URL, data=data, files=files)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if response.status_code == 200:
        res_json = response.json()
        answer = res_json.get("answer")
        routed_tool = res_json.get("routed_tool")
        meta = res_json.get("metadata", {})
        inf_time = meta.get("inference_time_ms", round(elapsed_ms, 2))
        model = meta.get("model")
        device = meta.get("device")
        quant = meta.get("quantization")

        print(f"Status Code: 200 SUCCESS")
        print(f"Routed Tool: {routed_tool}")
        print(f"Model: {model} ({device}, {quant})")
        print(f"Question: {t['question']}")
        print(f"Answer: {answer}")
        print(f"Inference Time: {inf_time} ms\n")

        results.append({
            "test": t["id"],
            "image_type": t["type"],
            "question": t["question"],
            "answer": answer,
            "inference_time_ms": inf_time,
            "status": "PASS"
        })
    else:
        print(f"Status Code: {response.status_code} FAILURE")
        print(f"Response: {response.text}\n")
        results.append({
            "test": t["id"],
            "image_type": t["type"],
            "question": t["question"],
            "answer": "ERROR",
            "inference_time_ms": 0,
            "status": "FAIL"
        })

print("==================================================")
print(" SUMMARY RESULTS ")
print("==================================================")
print(json.dumps(results, indent=2))
