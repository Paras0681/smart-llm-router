import asyncio, logging, time
from contextlib import asynccontextmanager
import asyncpg, httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from redis.exceptions import RedisError
from app import cache, config
from app.providers import call_ollama
from app.router import choose, fallback_chain

LIMIT = config.RATE_LIMIT
WINDOW = config.RATE_WINDOW
pool = None
log = logging.getLogger("router.cache")

@asynccontextmanager
async def lifespan(app):
    global pool
    for _ in range(30):
        try:
            pool = await asyncpg.create_pool(config.DATABASE_URL)
            break
        except (OSError, asyncpg.PostgresError):
            await asyncio.sleep(1)

    else:
        raise RuntimeError("database unreachable")

    await pool.execute("""
    CREATE TABLE IF NOT EXISTS request_log(
        id SERIAL PRIMARY KEY,
        ts TIMESTAMPTZ DEFAULT now(),
        user_id TEXT, prompt_chars INT, tier TEXT, model TEXT,
        cache TEXT, fallback_used BOOLEAN, latency_ms FLOAT, status INT)""")

    yield
    await pool.close()


app = FastAPI(lifespan=lifespan)

class ChatIn(BaseModel):
    prompt: str
    model: str | None = None

def get_user(request: Request) -> str:
    return request.headers.get("x-user-id") or request.client.host

async def rate_limit(request: Request) -> str:
    window = int(time.time() // WINDOW)
    key = f"rl:{get_user(request)}:{window}"
    try:
        count = await cache.r.incr(key)
        if count == 1:
            await cache.r.expire(key, WINDOW)
        if count > LIMIT:
            retry = WINDOW - int(time.time()) % WINDOW
            raise HTTPException(
                status_code=429, 
                detail="rate limit exceeded",
                headers={"Retry-After": str(retry)}
            )
    except RedisError as e:
        log.warning("redis get failed (%s), skipping cache", type(e).__name__)
        log.warning("redis set failed (%s), result not cached", type(e).__name__)
        return

async def log_request(user, prompt, tier, model, cache_status, fallback, latency, status):
    try:
        await pool.execute(
        "INSERT INTO request_log(user_id, prompt_chars, tier, model, cache, "
        "fallback_used, latency_ms, status) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)",
        user, len(prompt), tier, model, cache_status, fallback, latency, status
        )
    except Exception:
        pass

@app.post("/chat", dependencies=[Depends(rate_limit)])
async def chat(body: ChatIn, request: Request):
    user = get_user(request)
    if body.model:
        tier, model, reason = "manual", [body.model], "model set by caller"
    else:
        tier, first, reason = choose(body.prompt)
        models = fallback_chain(first)

    key = cache.make_key(models[0], body.prompt)
    start = time.perf_counter()

    if(out := await cache.get(key)):
        latency = round((time.perf_counter() - start) * 1000, 1)
        out.update(cache="HIT", latency_ms=latency)
        await log_request(
            user, 
            body.prompt, 
            out["tier"], 
            out["model"], 
            "HIT",
            False, 
            latency, 
            200
        )
        return out

    errors = []
    for m in models:
        try:
            answer = await call_ollama(m, body.prompt)
            break
        except httpx.HTTPError as e:
            errors.append(f"{m}:{type(e).__name__}")

    else:
        latency = round((time.perf_counter()-start)*1000, 1)
        await log_request(user, body.prompt, tier, None, "MISS", True, latency, 502)
        raise HTTPException(status_code=502, detail=errors)

    fallback_used = m != models[0]
    result = {
        "answer": answer, 
        "model": m, 
        "tier": tier, 
        "reason": reason, 
        "fallback_used": fallback_used, 
        "errors": errors
    }

    if not fallback_used:
        await cache.set(key, result)

    latency = round((time.perf_counter() - start) * 1000, 1)
    await log_request(user, body.prompt, tier, m, "MISS", fallback_used, latency, 200)
    return {**result, "cache": "MISS", "latency_ms": latency}

@app.get("/health")
async def health():
    checks = {}
    try:
        await asyncio.wait_for(cache.r.ping(), timeout=1) 
        checks["redis"] = "ok"
    except Exception:
        checks["redis"] = "down"

    try:
        await asyncio.wait_for(pool.fetchval("SELECT 1"), timeout=1)
        checks["db"] = "ok"
    except Exception:
        checks["db"] = "down"

    if checks["db"] != "ok":
        return JSONResponse(status_code=503, content={"status": "unhealthy", **checks})
    return {"status": "ok" if checks["redis"] == "ok" else "degraded", **checks}

@app.get("/stats")
async def stats():
    rows = await pool.fetch("""
        SELECT tier, model, count(*) AS requests,
               round(avg(latency_ms)::numeric, 1)::float AS avg_ms,
               count(*) FILTER (WHERE cache = 'HIT') AS cache_hits,
               count(*) FILTER (WHERE fallback_used) AS fallbacks
        FROM request_log GROUP BY tier, model ORDER BY requests DESC
    """)
    return [dict(row) for row in rows]
