import requests
import json
import time

API_URL = "http://127.0.0.1:8000/api/v1/analyze/upload"

tests = [
    {
        "id": "TEST 1 — Basic VQA",
        "image": "data/test_assets/normal_test_image.png",
        "question": "What is in this image?",
        "expected_spatial": False,
    },
    {
        "id": "TEST 2 — Presence VQA",
        "image": "data/test_assets/rs_test_image.png",
        "question": "Is there water visible in this image?",
        "expected_spatial": False,
    },
    {
        "id": "TEST 3 — Spatial Question (Buildings)",
        "image": "data/test_assets/rs_test_image.png",
        "question": "Where are the buildings?",
        "expected_spatial": True,
    },
    {
        "id": "TEST 4 — Object Location (Water/River)",
        "image": "data/test_assets/rs_test_image.png",
        "question": "Where is the water?",
        "expected_spatial": True,
    },
    {
        "id": "TEST 5 — Land-cover Question",
        "image": "data/test_assets/rs_test_image.png",
        "question": "Is there agricultural land?",
        "expected_spatial": False,
    }
]

print("==================================================")
print(" TASK 7.9 — DEMO VISUAL EVIDENCE + VQA GROUNDING  ")
print("==================================================\n")

results = []

for t in tests:
    print(f"--- Running {t['id']}: '{t['question']}' ---")
    start = time.perf_counter()
    with open(t["image"], "rb") as f:
        files = [("files", (t["image"], f, "image/png"))]
        data = {"query": t["question"]}
        response = requests.post(API_URL, data=data, files=files)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if response.status_code == 200:
        res_json = response.json()
        answer = res_json.get("answer")
        meta = res_json.get("metadata", {})
        boxes = meta.get("boxes", [])
        vqa_time = meta.get("vqa_inference_time_ms", 0.0)
        g_time = meta.get("grounding_inference_time_ms", 0.0)
        tot_time = meta.get("total_inference_time_ms", round(elapsed_ms, 2))

        print(f"Status Code: 200 SUCCESS")
        print(f"Question: {t['question']}")
        print(f"PaliGemma Answer: {answer}")
        print(f"Boxes Count: {len(boxes)}")
        if boxes:
            print(f"Boxes Detail: {json.dumps(boxes)}")
        print(f"VQA Time: {vqa_time} ms | Grounding Time: {g_time} ms | Total Time: {tot_time} ms\n")

        results.append({
            "test": t["id"],
            "question": t["question"],
            "vqa_answer": answer,
            "boxes_count": len(boxes),
            "boxes": boxes,
            "vqa_time_ms": vqa_time,
            "grounding_time_ms": g_time,
            "total_time_ms": tot_time,
            "status": "PASS"
        })
    else:
        print(f"Status Code: {response.status_code} FAILURE")
        print(f"Response: {response.text}\n")
        results.append({
            "test": t["id"],
            "question": t["question"],
            "vqa_answer": "ERROR",
            "boxes_count": 0,
            "boxes": [],
            "vqa_time_ms": 0,
            "grounding_time_ms": 0,
            "total_time_ms": 0,
            "status": "FAIL"
        })

print("==================================================")
print(" SUMMARY RESULTS ")
print("==================================================")
print(json.dumps(results, indent=2))
