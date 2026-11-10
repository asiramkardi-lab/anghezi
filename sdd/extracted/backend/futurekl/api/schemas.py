from __future__ import annotations
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator

Sem = Literal["remove", "mask", "zero"]
Kld = Literal["full_to_removed", "removed_to_full"]


class _Common(BaseModel):
    model_id: str = Field(min_length=1, max_length=200)
    m: int = Field(32, ge=1, le=512)
    semantics: Sem = "remove"
    kl_direction: Kld = "full_to_removed"
    sink: int = Field(4, ge=0, le=64)
    batch_size: int = Field(8, ge=1, le=256)
    min_m_eff: int = Field(4, ge=1, le=64)


class OracleParams(_Common):
    prompt: str = Field(min_length=1, max_length=200_000)
    max_tokens: int = Field(4096, ge=8, le=32768)
    truncate: bool = False
    continuation: Optional[str] = None

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt نباید خالی باشد")
        return v


class SanityParams(_Common):
    items: list[str] = Field(min_length=5, max_length=200)
    frac: float = Field(0.2, gt=0, le=0.5)
    seed: int = 11
    max_tokens: int = Field(1024, ge=16, le=32768)
    alpha: float = Field(0.05, gt=0, lt=0.5)

    @field_validator("items")
    @classmethod
    def _items_ok(cls, v: list[str]) -> list[str]:
        if any(not s.strip() for s in v):
            raise ValueError("هیچ آیتمی نباید خالی باشد")
        return v


class _ItemTexts(BaseModel):
    items: list[str] = Field(min_length=1, max_length=200)
    max_tokens: int = Field(1024, ge=16, le=32768)

    @field_validator("items")
    @classmethod
    def _items_ok(cls, v: list[str]) -> list[str]:
        if any(not s.strip() for s in v):
            raise ValueError("هیچ آیتمی نباید خالی باشد")
        return v


class StabilityParams(_Common, _ItemTexts):
    """T050 — importance-map stability under greedy / sampled / gold continuations."""
    gold: Optional[list[Optional[str]]] = None   # parallel to items; None entries skipped
    sample_seed: int = 0
    flag_below: float = Field(0.8, gt=0, le=1)   # exceptions surfaced below this rho

    @field_validator("gold")
    @classmethod
    def _gold_len(cls, v):
        return v


class CrossModelParams(BaseModel):
    """T051 — cross-model (e.g. base vs instruction-tuned) agreement on identical tokenisation."""
    model_ids: list[str] = Field(min_length=2, max_length=2)
    items: list[str] = Field(min_length=1, max_length=200)
    m: int = Field(32, ge=1, le=512)
    semantics: Sem = "remove"
    kl_direction: Kld = "full_to_removed"
    sink: int = Field(4, ge=0, le=64)
    batch_size: int = Field(8, ge=1, le=256)
    min_m_eff: int = Field(4, ge=1, le=64)
    max_tokens: int = Field(1024, ge=16, le=32768)
    frac: float = Field(0.2, gt=0, le=0.5)

    @field_validator("items", "model_ids")
    @classmethod
    def _nonblank(cls, v: list[str]) -> list[str]:
        if any(not s.strip() for s in v):
            raise ValueError("مدل/آیتم خالی مجاز نیست")
        return v


class BenchParams(_Common, _ItemTexts):
    """T060/T061 — judge eviction methods against the oracle."""
    methods: Optional[list[str]] = None   # None => all registered methods
    frac: float = Field(0.2, gt=0, le=0.5)
    seed: int = 11


class LearnedTrainParams(_Common, _ItemTexts):
    """T070/T071 — dataset + surrogate training with prompt-level splits."""
    seed: int = 7
    epochs: int = Field(60, ge=1, le=2000)
    models: list[Literal["linear", "mlp"]] = ["linear", "mlp"]


PARAM_MODELS: dict[str, type[BaseModel]] = {"oracle": OracleParams, "verify.sanity": SanityParams,
                                             "verify.stability": StabilityParams,
                                             "verify.cross_model": CrossModelParams,
                                             "bench": BenchParams, "learned.train": LearnedTrainParams}
ALL_KINDS = {
    "oracle": "T019", "verify.sanity": "T020", "verify.stability": "T050",
    "verify.cross_model": "T051", "bench": "T060", "learned.train": "T071",
}


class JobCreate(BaseModel):
    kind: str
    params: dict[str, Any]
    force: bool = False
