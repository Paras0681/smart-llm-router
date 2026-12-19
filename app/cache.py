import hashlib, json, logging, os
import redis.asyncio as redis
from redis.exceptions import RedisError
from app import config

log = logging.getLogger("router.cache")
r = redis.from_url(config.REDIS_URL, socket_connect_timeout=0.5, socket_timeout=0.5)

def normalize(prompt: str) -> str:
    text = " ".join(prompt.split())
    return text if "```" in prompt else text.lower()

def make_key(model: str, prompt: str) ->str:
    digest = hashlib.sha256(f"{model}:{normalize(prompt)}".encode()).hexdigest()
    return "chat: " + digest

async def get(key: str) -> dict | None:
    try:
        hit = await r.get(key)
    except RedisError:
        log.warning("redis get failed... skipping cache.", exc_info=True)
        return None
    return json.loads(hit) if hit else None

async def set(key: str, value: dict, ttl: int = 3600) -> None:
    try:
        await r.set(key, json.dumps(value), ex=ttl)
    except RedisError:
        log.warning("redis set failed... result not cached.", exc_info=True)
