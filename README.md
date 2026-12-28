# harald-spectral

Retrieval-augmented outcome prediction for Swedish tenancy disputes.

## About

This project investigates whether retrieval-augmented language models can predict
the outcome of Swedish rental disputes under Jordabalken 12 kap. (hyreslagen), and
whether their reasoning cites the law the court actually relied on.

The focus is on court decisions in case types with a clear
bifall/avslag outcome, such as lägenhetsbyte, andrahandsuthyrning and
förlängning av hyresavtal.

Systems range from simple baselines to an LLM agent that can search law text and
earlier cases. They are evaluated on outcome prediction, retrieval quality and
citation accuracy.

## LLM and RAG strategies (`src/LLM`)

```python
from src.LLM import LLM, NoRAG, NaiveRAG, MultiQueryRAG, AgenticRAG

llm = LLM("local")                    # AI-Sweden-Models/gpt-sw3-6.7b-v2-instruct (gated: accept license + `hf auth login`)
llm = LLM("gemini", api_key="...")    # or GEMINI_API_KEY in the environment / .env

result = MultiQueryRAG(llm, n_queries=3, k_per_query=3, max_docs=5).run("Får jag hyra ut i andra hand?")
result.answer, result.queries, result.source_ids
```

| Pipeline        | Backends      | Context knobs                                   |
|-----------------|---------------|-------------------------------------------------|
| `NoRAG`         | local, gemini | –                                               |
| `NaiveRAG`      | local, gemini | `k`, `max_chars`                                |
| `MultiQueryRAG` | local, gemini | `n_queries`, `k_per_query`, `max_docs`, `max_chars` |
| `AgenticRAG`    | gemini        | `k` (per search), `max_searches`                |

Prompts are in Swedish (`src/LLM/prompts.py`). GPT-SW3 has a 2048-token context, so keep
the retrieved context small (`max_chars` around 3000–4000).
