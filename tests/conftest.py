import json
import os
import types

# The app reads these at import time, so set them before anything imports `app`.
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("OLLAMA_URL", "http://localhost:11434")
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")

import httpx
import pytest
import pytest_asyncio
from fakeredis import FakeAsyncRedis, FakeServer

REAL_ASYNC_CLIENT = httpx.AsyncClient   # captured before any patching


def proxy_for(handler):
    """A stand-in for the `httpx` module whose AsyncClient talks to `handler`, not the network."""
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return REAL_ASYNC_CLIENT(*args, transport=transport, **kwargs)

    return types.SimpleNamespace(AsyncClient=factory, HTTPError=httpx.HTTPError)


class FakeOllama:
    """Fake chat endpoint: records which models were called, and can make models fail."""
    def __init__(self):
        self.calls = []
        self.down = set()

    def handler(self, request):
        model = json.loads(request.content)["model"]
        self.calls.append(model)
        if model in self.down:
            raise httpx.ConnectError("model down", request=request)
        return httpx.Response(200, json={"response": f"answer from {model}"})


class FakeEmbed:
    """Fake /api/embed endpoint with switchable failure modes."""
    def __init__(self):
        self.vector = [3.0, 4.0]
        self.mode = "ok"            # ok | connect | 500 | empty
        self.calls = []

    def handler(self, request):
        self.calls.append(json.loads(request.content))
        if self.mode == "connect":
            raise httpx.ConnectError("ollama down", request=request)
        if self.mode == "500":
            return httpx.Response(500, json={"error": "boom"})
        if self.mode == "empty":
            return httpx.Response(200, json={"embeddings": []})
        return httpx.Response(200, json={"embeddings": [self.vector]})


class StubRouter:
    """Replaces choose() in API tests: prompts containing 'hard' go to strong."""
    def __init__(self):
        self.calls = []

    async def __call__(self, prompt):
        from app.router import TIERS
        self.calls.append(prompt)
        tier = "strong" if "hard" in prompt.lower() else "cheap"
        return tier, TIERS[tier], "stub"


@pytest_asyncio.fixture
async def fake_redis(monkeypatch):
    from app import cache
    r = FakeAsyncRedis(server=FakeServer())      # fresh, isolated server per test
    monkeypatch.setattr(cache, "r", r)
    yield r
    try:
        await r.aclose()
    except AttributeError:
        await r.close()


@pytest.fixture
def ollama(monkeypatch):
    from app import providers
    fake = FakeOllama()
    monkeypatch.setattr(providers, "httpx", proxy_for(fake.handler))
    return fake


@pytest.fixture
def embed_mock(monkeypatch):
    from app import router
    fake = FakeEmbed()
    monkeypatch.setattr(router, "httpx", proxy_for(fake.handler))
    monkeypatch.setattr(router, "_model", {"weights": [1.0, 0.0], "bias": 0.0, "threshold": 0.5})
    return fake


@pytest.fixture
def stub_router(monkeypatch):
    from app import main
    stub = StubRouter()
    monkeypatch.setattr(main, "choose", stub)
    return stub


@pytest_asyncio.fixture
async def client(fake_redis, ollama, stub_router, monkeypatch):
    from app import main
    monkeypatch.setattr(main, "pool", None)       # no Postgres in unit tests
    monkeypatch.setattr(main, "LIMIT", 1000)      # rate-limit tests lower this themselves
    transport = httpx.ASGITransport(app=main.app)
    async with REAL_ASYNC_CLIENT(transport=transport, base_url="http://test") as c:
        yield c