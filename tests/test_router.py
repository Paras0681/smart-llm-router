import json
from pathlib import Path

import httpx
import pytest

from app import router
from app.router import TIERS, choose, embed, fallback_chain

CHEAP, STRONG = TIERS["cheap"], TIERS["strong"]


# ---------- unit tests (no Ollama needed) ----------

async def test_embed_is_l2_normalised_and_uses_the_task_prefix(embed_mock):
    vec = await embed("hello")
    assert vec == pytest.approx([0.6, 0.8])
    sent = embed_mock.calls[0]
    assert sent["model"] == router.EMBED_MODEL
    assert sent["input"] == router.PREFIX + "hello"


async def test_probability_above_threshold_routes_strong(embed_mock):
    embed_mock.vector = [3.0, 4.0]                # z = 0.6, p about 0.65
    tier, model, reason = await choose("some prompt")
    assert (tier, model) == ("strong", STRONG)
    assert reason.startswith("p_strong=")


async def test_probability_below_threshold_routes_cheap(embed_mock):
    embed_mock.vector = [-3.0, 4.0]               # z = -0.6, p about 0.35
    tier, model, _ = await choose("some prompt")
    assert (tier, model) == ("cheap", CHEAP)


async def test_threshold_is_inclusive(embed_mock):
    embed_mock.vector = [0.0, 1.0]                # z = 0, p = 0.5 exactly
    tier, _, _ = await choose("some prompt")
    assert tier == "strong"


async def test_long_prompt_goes_strong_without_an_embedding_call(embed_mock):
    tier, model, reason = await choose(" ".join(["word"] * 61))
    assert (tier, model) == ("strong", STRONG)
    assert "long" in reason
    assert embed_mock.calls == []


async def test_exactly_sixty_words_still_uses_the_classifier(embed_mock):
    await choose(" ".join(["word"] * 60))
    assert len(embed_mock.calls) == 1


async def test_code_block_goes_strong_without_an_embedding_call(embed_mock):
    tier, _, _ = await choose("what does this do?\n```python\nprint(1)\n```")
    assert tier == "strong"
    assert embed_mock.calls == []


@pytest.mark.parametrize("mode", ["connect", "500", "empty"])
async def test_embedding_failure_defaults_to_strong(embed_mock, mode):
    embed_mock.mode = mode
    tier, model, reason = await choose("What is a hash map?")
    assert (tier, model) == ("strong", STRONG)
    assert reason.startswith("router unavailable")


async def test_missing_model_file_raises_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(router, "_model", None)
    monkeypatch.setattr(router, "MODEL_PATH", tmp_path / "nope.json")
    with pytest.raises(FileNotFoundError, match="train_router"):
        await choose("What is a hash map?")


def test_fallback_chain_puts_the_chosen_model_first():
    assert fallback_chain(CHEAP) == [CHEAP, STRONG]
    assert fallback_chain(STRONG) == [STRONG, CHEAP]
    assert fallback_chain("custom:1b") == ["custom:1b", CHEAP, STRONG]


# ---------- integration test against the real classifier ----------

@pytest.fixture
async def real_ollama():
    if not router.MODEL_PATH.exists():
        pytest.skip("app/router_model.json not found (run eval/train_router.py)")
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            names = [m["name"] for m in (await c.get(f"{router.OLLAMA_URL}/api/tags")).json()["models"]]
    except httpx.HTTPError:
        pytest.skip("Ollama is not reachable")
    if not any(n.startswith(router.EMBED_MODEL) for n in names):
        pytest.skip(f"{router.EMBED_MODEL} is not pulled")
    await embed("warm up", timeout=120)


@pytest.mark.integration
async def test_real_router_meets_accuracy_floor_on_the_test_split(real_ollama):
    path = Path(__file__).parent / "data" / "prompts.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["split"] == "test"]
    results = [(r["label"], (await choose(r["prompt"]))[0]) for r in rows]
    accuracy = sum(t == p for t, p in results) / len(results)
    strong = [p for t, p in results if t == "strong"]
    strong_recall = strong.count("strong") / len(strong)
    assert accuracy >= 0.90, f"accuracy fell to {accuracy:.1%}"
    assert strong_recall >= 0.95, f"strong recall fell to {strong_recall:.1%}"