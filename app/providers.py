import os
import httpx
from app import config

OLLAMA = config.OLLAMA_URL

async def call_ollama(model: str, prompt: str) -> str:
    async with httpx.AsyncClient(timeout=60) as c:
        resp = await c.post(
            f"{OLLAMA}/api/generate",
            json={
                "model":model, 
                "prompt": prompt, 
                "stream": False
            })
    resp.raise_for_status()
    return resp.json()["response"]
