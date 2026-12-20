## Dataset

`tests/data/prompts.jsonl` holds 140 labeled prompts across SQL, Python, backend, frontend, devops, algorithms, security and ML (70 cheap / 70 strong). Each line has `prompt`, `label`, `domain`, `source` and `split`.

**Labeling rule**
- **strong**: multi-step reasoning, system or schema design, optimisation, debugging, or non-trivial code with logic.
- **cheap**: a definition, a syntax lookup, or a simple single-step task.

**Split:** 90 dev / 50 test, fixed seed (42). The router is tuned on dev only. Test is scored once, at the end.

**Regenerate:** the file is built by `eval/make_dataset.py`. To change a prompt or label, edit the lists in that script and run:

```bash
python eval/make_dataset.py
```

The fixed seed means a rerun gives the identical split.
