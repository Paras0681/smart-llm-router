# app/router.py
from app import config
import json
import logging
import math
import os
from pathlib import Path

import httpx

log = logging.getLogger("router.routing")

TIERS = {"cheap": "qwen2.5-coder:1.5b", "strong": "qwen2.5-coder:7b"}

OLLAMA_URL = OLLAMA = config.OLLAMA_URL
EMBED_MODEL = "nomic-embed-text"
PREFIX = "classification: "
MODEL_PATH = Path(__file__).with_name("router_model.json")
MAX_WORDS = 60

_model = None

def _load() -> dict:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{MODEL_PATH.name} not found: run `python eval/train_router.py` first"
            )
        _model = json.loads(MODEL_PATH.read_text())
    return _model

async def embed(text: str, timeout: float = 10) -> list[float]:
    """Return with L2-normaliesed embedding of a prompt."""
    async with httpx.AsyncClient(timeout= timeout) as c:
        resp = await c.post(f"{OLLAMA_URL}/api/embed",
                            json={"model": EMBED_MODEL, "input": PREFIX + text,
                                "keep_alive": "24h"})
    resp.raise_for_status()
    vec = resp.json()["embeddings"][0]
    norm = math.sqrt(sum(x*x for x in vec)) or 1.0
    return [x/ norm for x in vec]

def p_strong(vec: list[float]) -> float:
    m = _load()
    z = m["bias"] + sum(w * x for w, x in zip(m["weights"], vec))
    z = max(-30.0, min(30.0, z))
    return 1 / (1 + math.exp(-z))

async def choose(prompt: str):
    if len(prompt.split()) > MAX_WORDS  or "```" in prompt:
        return "strong", TIERS["strong"], "long or complex prompt"
    threshold = _load()["threshold"]
    try:
        p = p_strong(await embed(prompt))
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        log.warning("embedding failed (%s), routing to strong", type(e).__name__)
        return "strong", TIERS["strong"], f"router unavailable ({type(e).__name__}), defaulting to strong"
    tier = "strong" if p >= threshold else "cheap"
    return tier, TIERS[tier], f"p_strong={p:.2f}"

def fallback_chain(model: str):
    return [model] + [m for m in TIERS.values() if m != model]