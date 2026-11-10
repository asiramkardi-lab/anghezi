"""Lazy single-model cache (one GPU job at a time => keep only the last model resident)."""
from __future__ import annotations
import threading
from dataclasses import dataclass, field


@dataclass
class LoadedModel:
    model_id: str
    model: object
    tokenizer: object
    device: str
    dtype: str
    warnings: list[str] = field(default_factory=list)


class ModelProvider:
    def __init__(self, dtype: str = "bfloat16"):
        self._dtype, self._lock, self._cur = dtype, threading.Lock(), None

    def get(self, model_id: str) -> LoadedModel:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with self._lock:
            if self._cur and self._cur.model_id == model_id:
                return self._cur
            self._cur = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            warnings: list[str] = []
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = getattr(torch, self._dtype)
            if device == "cpu":
                dtype = torch.float32
                warnings.append("CUDA در دسترس نیست؛ اجرا روی CPU با float32 (کند).")
            elif dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                dtype = torch.float16
                warnings.append("bf16 پشتیبانی نمی‌شود؛ float16 استفاده شد.")
            try:
                tok = AutoTokenizer.from_pretrained(model_id)
                model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            except OSError as e:  # not found / gated / offline
                raise ValueError(f"بارگذاری مدل ممکن نشد: {model_id} ({str(e)[:160]})") from e
            self._cur = LoadedModel(model_id, model, tok, device, str(dtype).replace("torch.", ""), warnings)
            return self._cur
