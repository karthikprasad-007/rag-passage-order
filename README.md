# rag-passage-order

**Does a cache-friendly passage order hurt small language models?**

In retrieval-augmented generation (RAG), a system finds passages and puts them in the prompt before the question. If many prompts start with the same text, the server can reuse work and answer faster. A fixed passage order makes this happen more often, but it may also make the answers worse. This repo measures how much.

The study compares four passage orders on three sizes of Qwen2.5 (0.5B, 1.5B and 7B) and checks the result on a newer model, Granite 4.2 3B. It uses 3,000 questions from SQuAD and 3,000 from HotpotQA.

This is a replication and extension of earlier work. The design was written before any results:

- [Research plan](docs/research_plan.md): the question, hypotheses, measures and the meaning of "safe"
- [References](docs/references.md): the papers, datasets and models behind the study

A second repo, [rag-cache-server](https://github.com/karthikprasad-007/rag-cache-server), will use the results to build a fast RAG server.

## Results

TBD. There are no results yet. Every table and chart here will be built by a script from saved raw answers.

## Run the tests

You need Python 3.13. The tests need no GPU and download no models. In Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

On Linux, replace the first two lines with `python3.13 -m venv .venv` and `source .venv/bin/activate`.

## What is in this repo

| Path | What it is |
|---|---|
| `src/rag_passage_order/design.py` | The study design as code: models, datasets, orders and every planned run |
| `src/rag_passage_order/sample_size.py` | The arithmetic behind the choice of 3,000 questions |
| `docs/` | The research plan and the references |
| `tests/` | The tests, which GitHub Actions also runs |
