import io
import httpx
from PIL import Image

BASE_URL = "http://localhost:8000/api/v1"

def create_dummy_png(color=(100, 150, 200), size=(128, 128)):
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()

def run_tests():
    client = httpx.Client(base_url="http://localhost:8000/api/v1", timeout=120.0)

    print("=== TEST A & B: Two-Image Multi-Turn Conversation ===")
    img1 = create_dummy_png((60, 120, 80)) # Green-ish
    img2 = create_dummy_png((200, 50, 50)) # Red-ish changed

    # 1. First Turn: Change Detection
    files1 = [
        ("files", ("image1.png", img1, "image/png")),
        ("files", ("image2.png", img2, "image/png"))
    ]
    r1 = client.post("/analyze/upload", data={"query": "What changed between these images?"}, files=files1)
    res1 = r1.json()
    print(f"Turn 1 Query: 'What changed between these images?'")
    print(f"Turn 1 Decision: {res1.get('agent_decision', {}).get('detected_intent')} -> {res1.get('agent_decision', {}).get('selected_tool')}")
    assert res1.get('task') in ['change_analysis', 'change_detection']

    # 2. Second Turn (Repeated Query on same images): Follow-up Change Query
    files2 = [
        ("files", ("image1.png", img1, "image/png")),
        ("files", ("image2.png", img2, "image/png"))
    ]
    r2 = client.post("/analyze/upload", data={"query": "Which areas changed the most?"}, files=files2)
    res2 = r2.json()
    print(f"Turn 2 Query: 'Which areas changed the most?'")
    print(f"Turn 2 Decision: {res2.get('agent_decision', {}).get('detected_intent')} -> {res2.get('agent_decision', {}).get('selected_tool')}")
    assert res2.get('task') in ['change_analysis', 'change_detection']

    # 3. Third Turn (Test B - Optical + SAR on same images)
    files3 = [
        ("files", ("optical.png", img1, "image/png")),
        ("files", ("sar.png", img2, "image/png"))
    ]
    r3 = client.post("/analyze/upload", data={"query": "Analyze vegetation, water and built-up regions using both images."}, files=files3)
    res3 = r3.json()
    print(f"Turn 3 Query: 'Analyze vegetation, water and built-up regions using both images.'")
    print(f"Turn 3 Decision: {res3.get('agent_decision', {}).get('detected_intent')} -> {res3.get('agent_decision', {}).get('selected_tool')}")
    assert res3.get('task') in ['optical_sar', 'optical_sar_tool']

    print("\n=== TEST C: Single-Image VQA Multi-Turn ===")
    vqa_img = create_dummy_png((40, 80, 160)) # Water-ish blue
    files_vqa1 = [("files", ("vqa_target.png", vqa_img, "image/png"))]
    r_vqa1 = client.post("/analyze/upload", data={"query": "Is there water present in this area?"}, files=files_vqa1)
    res_vqa1 = r_vqa1.json()
    print(f"VQA Turn 1 Query: 'Is there water present in this area?'")
    print(f"VQA Turn 1 Decision: {res_vqa1.get('agent_decision', {}).get('detected_intent')} -> {res_vqa1.get('agent_decision', {}).get('model')}")
    print(f"VQA Turn 1 Answer: {res_vqa1.get('answer')}")
    assert res_vqa1.get('task') in ['vqa', 'rsvqa_tool']

    files_vqa2 = [("files", ("vqa_target.png", vqa_img, "image/png"))]
    r_vqa2 = client.post("/analyze/upload", data={"query": "What type of land cover is visible in this image?"}, files=files_vqa2)
    res_vqa2 = r_vqa2.json()
    print(f"VQA Turn 2 Query: 'What type of land cover is visible in this image?'")
    print(f"VQA Turn 2 Decision: {res_vqa2.get('agent_decision', {}).get('detected_intent')} -> {res_vqa2.get('agent_decision', {}).get('model')}")
    print(f"VQA Turn 2 Answer: {res_vqa2.get('answer')}")
    assert res_vqa2.get('task') in ['vqa', 'rsvqa_tool']

    print("\nALL VERIFICATION TESTS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    run_tests()
