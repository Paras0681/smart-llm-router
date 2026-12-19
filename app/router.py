# app/router.py
import re

TIERS = {"cheap": "qwen2.5-coder:1.5b", "strong": "qwen2.5-coder:7b"}

HARD = re.compile(
    r"\b(explain|step by step|optimi[sz]e|analy[sz]e|compare|design|debug|why|"
    r"trade-?offs?|performance|multiple joins|self[- ]join|window functions?|"
    r"cte|recursive|subquer(?:y|ies)|partition by|rank(?:s|ing)?|"
    r"second highest|nth highest)\b",
    re.I,
)

def choose(prompt: str):
    if len(prompt.split()) > 60 or "```" in prompt or HARD.search(prompt):
        return "strong", TIERS["strong"], "long or complex prompt"
    return "cheap", TIERS["cheap"], "short simple prompt"

def fallback_chain(model: str):
    return [model] + [m for m in TIERS.values() if m != model]