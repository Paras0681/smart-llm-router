# Smart LLM Router

A FastAPI service that sends each prompt to a small or large local model (Ollama), so easy questions are answered fast and hard ones get the stronger model.

![CI](badge-goes-here)  ![demo](docs/demo.gif)

## Features:
- Routes prompts to `qwen2.5-coder:1.5b` (cheap) or `7b` (strong)
- Redis response cache (normalised prompts, 1-hour TTL)
- Per-user rate limiting with `Retry-After`
- Automatic fallback to the other model if one fails
- Keeps working when Redis is down
- Request log in PostgreSQL and `/stats`, `/health` endpoints

## Architecture:
(mermaid diagram: client → FastAPI → rate limiter → router → cache → Ollama, plus Postgres log)

## Quickstart:
1. Install Ollama, run `ollama pull qwen2.5-coder:1.5b` and `ollama pull qwen2.5-coder:7b`
2. `cp .env` and set a password
3. `docker compose up --build`
4. Try it: `curl localhost:8000/chat -H "Content-Type: application/json" -d '{"prompt":"What is a primary key?"}'`

## API endpoints:
- `POST /chat`
- `GET /health`
- `GET /stats`

## How routing works:
- Currently the LLM takes the input from /chat and depending on the difficutly of the questions it uses weake or a stronger model this helps saving tokens and cost cutting.
- Redis is also used to show response from cache for same questions to avoid unecessary api calls.
- Rate limiter to prevent server from DdoS attacks. 

