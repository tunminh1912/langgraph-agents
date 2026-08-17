# LangGraph Agents — 4 Lessons

> A hands-on progression from a single ReAct agent to a multi-agent system with tracing, evaluation, and HTTP deployment. Built with **LangGraph 1.x**, **Google Gemini 3.1**, and **LangSmith**.

![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-green)
![Gemini](https://img.shields.io/badge/Gemini-3.1--flash--lite-orange?logo=google)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## What is this

A learning project that builds a **content-generation multi-agent system** step by step, so each concept is introduced only when it becomes necessary. Every lesson is a single runnable file with a clear focus.

By the end you have:
- A **star-topology multi-agent** (Supervisor + Researcher + Writer + Critic)
- An **evaluation framework** with rule-based checks and LLM-as-judge
- **LangSmith tracing** wired end-to-end
- A **deployable HTTP API** (LangGraph Server + Dockerfile)

## Architecture

```
                        HTTP / SSE
   ┌─────────┐          ─────────►          ┌──────────────────────┐
   │ Client  │                                │ LangGraph Server     │
   │ (SDK /  │◄──── streaming updates ─────  │  ┌────────────────┐  │
   │  curl)  │                                │  │  supervisor    │  │
   └─────────┘                                │  │      ↕         │  │
                                              │  │  researcher    │  │
   ┌─────────┐          traces                │  │  writer        │  │
   │LangSmith│ ◄──────────────────────────    │  │  critic        │  │
   └─────────┘          eval batches          │  └────────────────┘  │
                                              └──────────────────────┘
```

## Lessons

| # | File | Concept |
|---|---|---|
| 1 | [`src/lesson1_single_agent.py`](src/lesson1_single_agent.py) | Single ReAct agent, `StateGraph` built by hand, `ToolNode`, conditional edge |
| 2 | [`src/lesson2_supervisor.py`](src/lesson2_supervisor.py) | Multi-agent supervisor with Pydantic **structured output** routing, prebuilt sub-agent |
| 3 | [`src/lesson3_eval.py`](src/lesson3_eval.py) | Eval framework: rule checks + LLM-as-judge, LangSmith tracing |
| 4 | [`src/lesson4_client.py`](src/lesson4_client.py) + [`langgraph.json`](langgraph.json) | HTTP deployment with LangGraph Server, sync + streaming client |

## Quickstart

```bash
# 1. Install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone + install deps
git clone <this-repo> && cd langgraph-agents
uv sync

# 3. Add your keys
cp .env.example .env
# Edit .env: GOOGLE_API_KEY (required), LANGSMITH_API_KEY (optional)

# 4. Run each lesson
uv run python -m src.lesson1_single_agent "Tính 2^10 và thủ đô Peru là gì?"
uv run python -m src.lesson2_supervisor  "Viết đoạn 100 từ về LangGraph"
uv run python -m src.lesson3_eval        # runs the 3-case eval suite

# 5. Deploy as HTTP server
uv run langgraph dev --no-browser --port 2024
# in another terminal:
uv run python -m src.lesson4_client stream
```

## Tech stack

| Purpose | Choice | Why |
|---|---|---|
| Agent framework | **LangGraph 1.x** | Industry standard for stateful multi-agent |
| LLM | **Gemini 3.1 flash-lite** | Free tier is generous; alias auto-updates |
| Structured output | **Pydantic v2** | Native support in LangChain, ge/le validators |
| Tracing / eval | **LangSmith** | Free 5k traces/mo, deep waterfall UI |
| Package manager | **uv** | 10-100× faster than pip, lockfile guarantees repro |
| Deployment | **LangGraph Server** + Docker | REST + SSE streaming out of the box |

## Sample eval output

```
case                 time  critic  judge  len   kw
──────────────────────────────────────────────────────
langgraph_intro     12.7s       9     10    ✓    ✓
rag_explain         22.8s       9     10    ✗    ✓
mcp_definition      30.0s       9     10    ✓    ✓
──────────────────────────────────────────────────────
TOTAL               21.8s     9.0   10.0  2/3  3/3
```

The eval framework caught that `rag_explain` produced a 158-word article (target 120, cap 150) even though the in-graph critic scored it 9/10 — a real quality gap the pipeline missed. Detecting this kind of drift is the whole point of an external eval.

## Deploy

**Local dev server:**
```bash
uv run langgraph dev --no-browser --port 2024
# → REST at :2024, Studio UI at https://smith.langchain.com/studio/?baseUrl=http://localhost:2024
```

**Docker:**
```bash
docker build -t langgraph-agents .
docker run -p 2024:2024 --env-file .env langgraph-agents
```

**Cloud targets** (unchanged Docker image): Fly.io, Railway, Google Cloud Run, Modal.

## Repository layout

```
langgraph-agents/
├── src/
│   ├── lesson1_single_agent.py   # ReAct from scratch
│   ├── lesson2_supervisor.py     # 4-agent supervisor
│   ├── lesson3_eval.py           # eval framework
│   └── lesson4_client.py         # HTTP client
├── langgraph.json                # server config
├── Dockerfile                    # container build
├── pyproject.toml                # deps (uv-managed)
└── .env.example                  # required env vars
```

## Roadmap

- [ ] `tests/` — unit tests for evaluators (pytest)
- [ ] Long-term memory via SQLite checkpointer (per-user threads)
- [ ] Human-in-the-loop approval node before Writer publishes
- [ ] Migrate Writer to `gemini-3.1-pro-preview` for quality comparison
- [ ] n8n webhook trigger → this API for content pipeline automation

## License

MIT
