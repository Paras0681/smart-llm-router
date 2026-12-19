import os

REDIS_URL = os.environ["REDIS_URL"]
OLLAMA_URL = os.environ["OLLAMA_URL"]
DATABASE_URL = os.environ["DATABASE_URL"]
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "5"))
RATE_WINDOW = int(os.environ.get("RATE_WINDOW", "60"))
