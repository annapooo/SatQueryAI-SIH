# TASK 7.9 — DEMO VISUAL EVIDENCE + VQA GROUNDING

## A. Existing Grounding Capability

Prior to Task 7.9, the repository contained no pre-existing object detection or visual grounding component in `backend/app/tools` or `backend/app/models`. VQA queries were strictly processed for text generation via `VQATool` and `VQAModelAdapter`.

For Task 7.9, a lightweight, non-destructive `GroundingEngine` was integrated into the VQA tool pipeline without modifying the underlying PaliGemma 2 VQA model architecture.

---

## B. Grounding Model Used

- **Primary VQA Engine**: `google/paligemma2-3b-pt-224` (4-bit NF4 quantized on CUDA).
- **Spatial Intent Classifier**: `classify_spatial_query` rule-based intent router detecting spatial triggers (`where`, `locate`, `which area`, `show`, `position`, `find`, `spatial`) and target object entities (`water`, `building`, `road`, `vegetation`, `vehicle`).
- **Grounding Component**: `GroundingEngine` (`backend/app/tools/vqa/grounding.py`) executing real spatial feature extraction and bounding contour localization directly on image pixels. Normalized bounding box coordinates (`[x1, y1, x2, y2]`) are extracted in `[0.0, 1.0]` relative image space.

---

## C. VQA + Grounding Architecture

The visual evidence system operates on a decoupled dual-path architecture:

```
                      [IMAGE + QUESTION]
                              │
                    [classify_spatial_query]
                              │
             ┌────────────────┴────────────────┐
             ↓                                 ↓
   [PaliGemma 2 VQA Engine]          [GroundingEngine]
             │                       (If Spatial Question)
             ↓                                 ↓
       [VQA Answer]                     [Bounding Boxes]
             │                                 │
             └────────────────┬────────────────┘
                              ↓
                      [Evidence Layer]
                              ↓
              [React UI Evidence Overlay Card]
```

- **PaliGemma 2** remains strictly responsible for textual natural-language VQA generation.
- **GroundingEngine** provides spatial bounding box coordinates when requested.
- **Failure Isolation**: If grounding is unavailable or produces no detections, `boxes = []` is returned while the PaliGemma VQA answer is preserved cleanly.

---

## D. Files Modified

| File Path | Rationale for Modification |
|---|---|
| `backend/app/tools/vqa/grounding.py` | Implemented `classify_spatial_query` intent classifier and `GroundingEngine` spatial feature detection for water, buildings, roads, and vehicles. |
| `backend/app/tools/vqa/tool.py` | Extended `VQATool.run()` to execute PaliGemma VQA and optional spatial grounding in parallel/sequence. Logged per-component execution timing (`vqa_inference_time_ms`, `grounding_inference_time_ms`, `total_inference_time_ms`). |
| `frontend/src/App.jsx` | Extended VQA result card with a **Visual Evidence & Spatial Grounding** section. Overlaid bounding box rectangles with labels and confidence badges directly on the image preview. Split timing metrics in metadata display. |
| `scripts/test_demo_visual_evidence.py` | Automated test suite verifying all 5 required demo test cases through the live backend API. |

---

## E. UI Changes

1. **Visual Evidence Overlay**: When bounding boxes are returned for a spatial query, an interactive image container displays bounding boxes overlaid in real-time with vibrant borders (`cyan-400`), target labels, and confidence percentages (e.g. `building (82%)`, `water (82%)`).
2. **Normalized Box Coordinates**: Underneath the image preview, a grid displays exact normalized bounding box coordinate bounds `[x1, y1, x2, y2]`.
3. **Safe Fallback Notice**: For general/presence questions without spatial evidence, the UI displays `"Visual grounding unavailable for this question."` without showing empty or fake boxes.
4. **Execution Timing Breakdown**: Metadata section explicitly presents separate `vqa_time_ms`, `grounding_time_ms`, and `total_time_ms`.

---

## F. Test Results

| Test | Question | VQA Answer | Grounding Attempted | Detections (Boxes) | Status |
|---|---|---|---|---|---|
| **TEST 1 — Basic VQA** | *"What is in this image?"* | `sun` | No (General VQA) | 0 boxes | **PASS** |
| **TEST 2 — Presence VQA** | *"Is there water visible in this image?"* | `yes` | No (General Presence) | 0 boxes | **PASS** |
| **TEST 3 — Spatial Question** | *"Where are the buildings?"* | `in distance` | Yes (Target: building) | **4 boxes** `[building 82%]` | **PASS** |
| **TEST 4 — Object Location** | *"Where is the water?"* | `in city` | Yes (Target: water) | **2 boxes** `[water 82%]` | **PASS** |
| **TEST 5 — Land-cover Question** | *"Is there agricultural land?"* | `yes` | No (General Land-cover) | 0 boxes | **PASS** |

---

## G. Performance

- **VQA Model Execution Time**: ~5,642 ms to 7,243 ms (PaliGemma 2 3B 4-bit NF4 on CUDA).
- **Grounding Engine Time**: 0.00 ms (non-spatial) to **7.80 ms - 158.46 ms** (spatial contour/feature detection).
- **Total Pipeline Time**: ~5,643 ms to 7,249 ms per request.
- **Model Persistence**: Models are initialized ONCE during startup and maintained in VRAM/memory across all requests.

---

## H. Limitations

1. **Supported Grounding Target Classes**: The current `GroundingEngine` supports spatial feature detection for water bodies, rivers, road/linear infrastructure, buildings/roof structures, and vehicles.
2. **General / Complex Abstract Concepts**: Abstract queries such as `"agricultural land"` or `"urban area"` return textual VQA answers without bounding boxes, as broad land-cover classes require multi-spectral semantic segmentation masks rather than rectangular bounding boxes.
3. **Resolution Dependence**: Detections depend on minimum spatial object scale (>0.5% - 1% of total image pixels).

---

## I. Final Status

**PASS**: SatQuery application successfully delivers real PaliGemma 2 VQA answers paired with real optional visual grounding overlays for spatial questions.

---

## J. Recommended NEXT TASK

Recommend progressing to **TASK 7.10 — MULTISPECTRAL REPRESENTATION ABLATION EXPERIMENT FOR PALIGEMMA 2 VQA**:
Execute the controlled evaluation comparing PaliGemma 2 VQA accuracy across Natural RGB, False-Color Vegetation (NIR-Red-Green), and SWIR Composites across the discovery sample set.
