import pytest
import redis.exceptions

from app import cache, main
from app.router import TIERS

CHEAP, STRONG = TIERS["cheap"], TIERS["strong"]
EASY = "What is a hash map?"
HARD = "A hard question about database locking"


async def chat(client, prompt, user="u1", **extra):
    return await client.post("/chat", json={"prompt": prompt, **extra}, headers={"x-user-id": user})


# ---------- routing and caching ----------

async def test_easy_prompt_is_answered_by_the_cheap_model(client, ollama):
    r = await chat(client, EASY)
    body = r.json()
    assert r.status_code == 200
    assert (body["tier"], body["model"], body["cache"]) == ("cheap", CHEAP, "MISS")
    assert body["fallback_used"] is False
    assert ollama.calls == [CHEAP]


async def test_hard_prompt_is_answered_by_the_strong_model(client, ollama):
    body = (await chat(client, HARD)).json()
    assert (body["tier"], body["model"]) == ("strong", STRONG)


async def test_second_request_is_a_cache_hit_even_with_messy_spacing_and_case(client, ollama, stub_router):
    first = (await chat(client, EASY)).json()
    second = (await chat(client, "  what IS a   hash map?  ")).json()
    assert first["cache"] == "MISS"
    assert second["cache"] == "HIT"
    assert second["answer"] == first["answer"]
    assert ollama.calls == [CHEAP]                 # the model ran once
    assert len(stub_router.calls) == 1             # a hit skips routing too


async def test_different_prompts_do_not_share_a_cache_entry(client, ollama):
    await chat(client, EASY)
    body = (await chat(client, "What is a queue?")).json()
    assert body["cache"] == "MISS"
    assert ollama.calls == [CHEAP, CHEAP]


# ---------- manual model override ----------

async def test_manual_model_skips_the_router(client, ollama, stub_router):
    body = (await chat(client, HARD, model="custom:1b")).json()
    assert (body["tier"], body["model"]) == ("manual", "custom:1b")
    assert stub_router.calls == []
    assert ollama.calls == ["custom:1b"]


async def test_manual_and_automatic_answers_are_cached_separately(client, ollama):
    await chat(client, EASY)
    body = (await chat(client, EASY, model="custom:1b")).json()
    assert body["cache"] == "MISS"
    assert ollama.calls == [CHEAP, "custom:1b"]


# ---------- fallback ----------

async def test_strong_down_falls_back_to_cheap_and_is_not_cached(client, ollama):
    ollama.down = {STRONG}
    first = (await chat(client, HARD)).json()
    assert first["model"] == CHEAP
    assert first["tier"] == "strong"               # the tier the router chose
    assert first["fallback_used"] is True
    assert len(first["errors"]) == 1 and first["errors"][0].startswith(STRONG)
    assert ollama.calls == [STRONG, CHEAP]

    second = (await chat(client, HARD)).json()
    assert second["cache"] == "MISS"               # a degraded answer must not be cached
    assert ollama.calls == [STRONG, CHEAP, STRONG, CHEAP]


async def test_service_recovers_when_the_strong_model_comes_back(client, ollama):
    ollama.down = {STRONG}
    await chat(client, HARD)
    ollama.down.clear()
    recovered = (await chat(client, HARD)).json()
    assert (recovered["model"], recovered["fallback_used"]) == (STRONG, False)
    assert (await chat(client, HARD)).json()["cache"] == "HIT"


async def test_cheap_down_falls_back_to_strong(client, ollama):
    ollama.down = {CHEAP}
    body = (await chat(client, EASY)).json()
    assert (body["model"], body["fallback_used"]) == (STRONG, True)


async def test_both_models_down_returns_502_with_both_errors(client, ollama):
    ollama.down = {CHEAP, STRONG}
    r = await chat(client, HARD)
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert len(detail) == 2
    assert {d.rsplit(":", 1)[0] for d in detail} == {CHEAP, STRONG}


# ---------- rate limiting ----------

async def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(main, "LIMIT", 3)
    monkeypatch.setattr(main.time, "time", lambda: 1_000_030.0)   # frozen: 10 s into a 60 s window
    for _ in range(3):
        assert (await chat(client, EASY)).status_code == 200
    r = await chat(client, EASY)
    assert r.status_code == 429
    assert r.json()["detail"] == "rate limit exceeded"
    assert r.headers["retry-after"] == "50"


async def test_rate_limit_is_per_user(client, monkeypatch):
    monkeypatch.setattr(main, "LIMIT", 1)
    assert (await chat(client, EASY, user="alice")).status_code == 200
    assert (await chat(client, EASY, user="alice")).status_code == 429
    assert (await chat(client, EASY, user="bob")).status_code == 200


async def test_rate_limit_resets_in_the_next_window(client, monkeypatch):
    monkeypatch.setattr(main, "LIMIT", 1)
    monkeypatch.setattr(main.time, "time", lambda: 1_000_030.0)
    assert (await chat(client, EASY)).status_code == 200
    assert (await chat(client, EASY)).status_code == 429
    monkeypatch.setattr(main.time, "time", lambda: 1_000_030.0 + main.WINDOW)
    assert (await chat(client, EASY)).status_code == 200


# ---------- Redis failure ----------

class DeadRedis:
    def __getattr__(self, name):
        async def fail(*args, **kwargs):
            raise redis.exceptions.ConnectionError("redis down")
        return fail


async def test_chat_still_works_when_redis_is_down(client, ollama, monkeypatch):
    monkeypatch.setattr(cache, "r", DeadRedis())
    for _ in range(2):
        r = await chat(client, EASY)
        assert r.status_code == 200
        assert r.json()["cache"] == "MISS"         # no cache, but still answered
    assert ollama.calls == [CHEAP, CHEAP]


async def test_health_reports_each_component(client):
    r = await client.get("/health")
    assert r.status_code == 503                    # no database in unit tests
    body = r.json()
    assert (body["redis"], body["db"]) == ("ok", "down")