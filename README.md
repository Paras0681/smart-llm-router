# Smart LLM Router

A FastAPI service that sends each prompt to a small or large local model (Ollama), so easy questions are answered fast and hard ones get the stronger model.

![CI](badge-goes-here)  ![demo](docs/demo.gif)

## Features
- Routes prompts to `qwen2.5-coder:1.5b` (cheap) or `7b` (strong)
- Redis response cache (normalised prompts, 1-hour TTL)
- Per-user rate limiting with `Retry-After`
- Automatic fallback to the other model if one fails
- Keeps working when Redis is down
- Request log in PostgreSQL and `/stats`, `/health` endpoints

## Architecture
(mermaid diagram: client → FastAPI → rate limiter → router → cache → Ollama, plus Postgres log)

## Quickstart
1. Install Ollama, run `ollama pull qwen2.5-coder:1.5b` and `ollama pull qwen2.5-coder:7b`
2. `cp .env.example .env` and set a password
3. `docker compose up --build`
4. Try it: `curl localhost:8000/chat -H "Content-Type: application/json" -d '{"prompt":"What is a primary key?"}'`

## API
`POST /chat`, `GET /health`, `GET /stats`, with an example response for each.

## How routing works
Short description of the current router, and the classifier once T07 is done.

## Dataset and evaluation
(the dataset section I gave you earlier)
