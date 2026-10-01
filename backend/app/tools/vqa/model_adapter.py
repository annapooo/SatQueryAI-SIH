import os
import time
from typing import Dict, Any
from PIL import Image
import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from app.models.base import BaseRemoteSensingModel
from app.core.logging import logger


class PaliGemmaVQAModel:
    """Singleton inference engine for PaliGemma 2 3B VQA model."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(PaliGemmaVQAModel, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        pass

    def load_model(self):
        if self._initialized:
            return

        import sys
        import gc
        import transformers.modeling_utils as mu
        mu.caching_allocator_warmup = lambda *args, **kwargs: None

        py_exe = sys.executable
        torch_ver = torch.__version__
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "None"

        logger.info("[PaliGemma] Loading model...")
        logger.info(f"[PaliGemma] Python executable: {py_exe}")
        logger.info(f"[PaliGemma] PyTorch version: {torch_ver}")
        logger.info(f"[PaliGemma] CUDA available: {cuda_avail}")
        logger.info(f"[PaliGemma] GPU: {gpu_name}")
        logger.info("[PaliGemma] Device: cuda")
        logger.info("[PaliGemma] Quantization: 4-bit NF4")
        print("[PaliGemma] Loading model...", flush=True)
        print(f"[PaliGemma] Python executable: {py_exe}", flush=True)
        print(f"[PaliGemma] PyTorch version: {torch_ver}", flush=True)
        print(f"[PaliGemma] CUDA available: {cuda_avail}", flush=True)
        print(f"[PaliGemma] GPU: {gpu_name}", flush=True)
        print("[PaliGemma] Device: cuda", flush=True)
        print("[PaliGemma] Quantization: 4-bit NF4", flush=True)

        if not cuda_avail:
            error_msg = "PaliGemma CUDA environment unavailable. Launch SatQuery using .venv-pali."
            logger.error(f"[PaliGemma] {error_msg}")
            print(f"[PaliGemma] ERROR: {error_msg}", flush=True)
            raise RuntimeError(error_msg)

        self.device = "cuda"
        self.quantization = "4-bit NF4"
        SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
        self.model_id = SNAPSHOT_DIR if os.path.exists(os.path.join(SNAPSHOT_DIR, "config.json")) else "google/paligemma2-3b-pt-224"

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )

        gc.collect()
        torch.cuda.empty_cache()

        self.model = PaliGemmaForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=quant_config,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        self.model.eval()

        gc.collect()
        torch.cuda.empty_cache()

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self._initialized = True

        logger.info("[PaliGemma] Model loaded successfully")
        logger.info(f"[PaliGemma] Device: {self.device}")
        logger.info(f"[PaliGemma] Quantization: {self.quantization}")
        print("[PaliGemma] Model loaded successfully", flush=True)
        print(f"[PaliGemma] Device: {self.device}", flush=True)
        print(f"[PaliGemma] Quantization: {self.quantization}", flush=True)

    def answer_query(self, query: str, image_path: str) -> Dict[str, Any]:
        self.load_model()
        logger.info("[PaliGemma] VQA request received")
        logger.info(f"[PaliGemma] Question: {query}")
        print("[PaliGemma] VQA request received", flush=True)
        print(f"[PaliGemma] Question: {query}", flush=True)

        start_time = time.perf_counter()

        if not image_path or not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        prompt = f"answer en {query}\n"

        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
            output_tokens = output[0][input_len:]
            answer = self.processor.decode(output_tokens, skip_special_tokens=True).strip()

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        logger.info(f"[PaliGemma] Answer: {answer}")
        logger.info(f"[PaliGemma] Inference time: {elapsed_ms:.2f} ms")
        print(f"[PaliGemma] Answer: {answer}", flush=True)
        print(f"[PaliGemma] Inference time: {elapsed_ms:.2f} ms", flush=True)

        return {
            "answer": answer,
            "confidence": 0.95,
            "observations": [f"PaliGemma 2 VQA prediction: '{answer}'"],
            "metadata": {
                "model": "google/paligemma2-3b-pt-224",
                "device": self.device,
                "quantization": self.quantization,
                "inference_time_ms": round(elapsed_ms, 2),
                "question": query,
                "answer": answer,
            }
        }


class VQAModelAdapter(BaseRemoteSensingModel):
    """Adapter bridging VQA tool with underlying PaliGemma 2 ML model."""

    def __init__(self, model_id: str = "google/paligemma2-3b-pt-224", device: str = "cuda"):
        super().__init__(model_id, device)
        self.engine = PaliGemmaVQAModel()
        self.is_loaded = True

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, query: str, image_path: str) -> Dict[str, Any]:
        return self.engine.answer_query(query, image_path)

