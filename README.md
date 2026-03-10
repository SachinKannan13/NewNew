# Employee Survey Insights Chatbot — Backend

An AI-powered FastAPI backend that lets employees and admins query company employee survey data using plain English. Powered by Claude (Anthropic), backed by Supabase, and deployable to Vercel or Render.

---

## What It Does

- Employees ask questions like *"What is my engagement score?"* or *"How do I compare to my department?"*
- Admins/developers ask *"What is the average score by department?"* or *"Which team has the lowest satisfaction?"*
- The backend translates natural language → SQL → executes on in-memory SQLite → composes a human-readable answer using Claude
- Role-based access: employees only see their own rows; admins see the full company dataset

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | FastAPI + Uvicorn |
| LLM | Anthropic Claude (`claude-sonnet-4-5`) |
| Database | Supabase (PostgreSQL) |
| SQL Engine | In-memory SQLite via pandas |
| Auth | PyJWT + bcrypt |
| Caching | cachetools TTLCache (company + query level) |
| Fuzzy Matching | rapidfuzz |
| Web Search | Tavily (optional) |
| Logging | structlog |
| Deployment | Vercel (serverless) / Render (container) |

---

## Project Structure

```
chatbot/
├── main.py                  # FastAPI app factory + middleware setup
├── run.py                   # Uvicorn launcher (local dev)
├── auth.py                  # Login + JWT decode
├── api/
│   └── index.py             # Vercel serverless entry point
├── src/
│   ├── api/
│   │   └── routes.py        # All API endpoints
│   ├── agent/
│   │   ├── chat_agent.py    # Main message handler + system prompt
│   │   ├── orchestrator.py  # Tool planner + runner
│   │   └── session_manager.py
│   ├── pipeline/
│   │   ├── question_classifier.py
│   │   ├── sql_generator.py
│   │   ├── sql_executor.py
│   │   ├── answer_composer.py
│   │   ├── query_preprocessor.py
│   │   ├── relatable_fallback_engine.py
│   │   └── web_researcher.py
│   ├── data/
│   │   ├── supabase_loader.py
│   │   ├── data_cleaner.py
│   │   └── schema_analyzer.py
│   ├── tools/
│   │   ├── sql_tool.py
│   │   ├── analytics_tool.py
│   │   ├── rag_tool.py
│   │   └── chart_tool.py
│   ├── cache/
│   │   ├── company_cache.py
│   │   └── query_cache.py
│   ├── memory/
│   │   └── conversation_memory.py
│   ├── rag/
│   │   ├── embedding_model.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   └── document_loader.py
│   ├── security/
│   │   ├── guardrails.py
│   │   ├── sql_validator.py
│   │   └── rate_limiter.py
│   ├── observability/
│   │   ├── tracing.py
│   │   └── metrics.py
│   ├── utils/
│   │   ├── llm_client.py
│   │   ├── text_utils.py
│   │   └── logger.py
│   └── config/
│       └── settings.py
├── docs/                    # RAG knowledge documents (optional)
├── requirements.txt
├── vercel.json
└── .env.example
```

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| POST | `/login` | None | Get JWT token |
| POST | `/chat` | JWT | Send a message, get an answer |
| POST | `/chat/stream` | JWT | Streaming version (NDJSON/SSE) |
| GET | `/health` | None | Health check |
| GET | `/companies` | JWT | List available company tables |
| POST | `/session/reset` | JWT | Clear session + query cache |
| GET | `/cache/info` | JWT (debug only) | Cache stats |

---

## Roles

| Role | Access |
|---|---|
| `employee` | Own rows only (filtered by `employee_code`) |
| `admin` | Full company dataset |
| `developer` | Full company dataset + can switch companies |

---

## Local Setup

### 1. Clone and install

```bash
git clone <repo-url>
cd chatbot
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in:

```env
ANTHROPIC_API_KEY=sk-ant-...
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your-service-role-key
JWT_SECRET=a-long-random-secret-string
```

Optional values:

```env
WEB_SEARCH_API_KEY=tvly-...        # Tavily — only needed for external benchmark queries
LLM_MODEL=claude-sonnet-4-5        # Default model
LOG_LEVEL=INFO                      # DEBUG for verbose logs
DEBUG=false                         # true enables hot reload
CORS_ALLOWED_ORIGINS=http://localhost:3000
COMPANY_CACHE_TTL_HOURS=4
QUERY_CACHE_TTL_HOURS=2
```

### 3. Run

```bash
python run.py
```

Server starts at `http://localhost:8000`

Auto-generated API docs available at `http://localhost:8000/docs`

---

## Supabase Setup

Each company's survey data must be stored as a **separate table** in Supabase, named after the company (spaces replaced with underscores, e.g. `Acme_Corp`).

User credentials must be stored in a `credentials` or `Credentials` table with columns:

| Column | Type | Description |
|---|---|---|
| `employee_code` | text | Unique user ID |
| `password` | text | bcrypt hash or plain text (legacy) |
| `company` | text | Company name |
| `role` | text | `employee`, `admin`, or `developer` |

---

## Authentication Flow

```
POST /login
  { "username": "EMP001", "password": "...", "company": "Acme" }

→ Returns:
  { "access_token": "<jwt>", "token_type": "bearer" }

→ Use in subsequent requests:
  Authorization: Bearer <jwt>
```

---

## Chat Request Flow

```
POST /chat
  { "session_id": "unique-session-id", "message": "What is the avg score?" }

→ Returns:
  {
    "session_id": "...",
    "response": "The average engagement score is 7.4...",
    "question_type": "average_score",
    "company": "Acme",
    "from_cache": false,
    "suggested_followups": ["Which department scored highest?", ...],
    "chart_hint": { "type": "bar", ... }
  }
```

---

## Deployment

### Vercel

The project includes `vercel.json` and `api/index.py` for Vercel serverless deployment.

```bash
vercel deploy
```

Set all `.env` values as **Environment Variables** in the Vercel dashboard.

> **Note:** `/chat/stream` (SSE streaming) does not work on Vercel serverless due to connection timeout limits. Use `/chat` instead.

### Render

Deploy as a **Web Service** with:

- Build command: `pip install -r requirements.txt`
- Start command: `python run.py`

Set all `.env` values as Environment Variables in Render dashboard.

Render supports streaming and persistent in-memory sessions between requests (no cold-start data loss).

---

## Caching

| Cache | Scope | TTL | What it stores |
|---|---|---|---|
| Company cache | Global (all users) | 4 hours | Full company DataFrame + schema metadata |
| Query cache | Per session | 2 hours | Answer for identical questions |
| Session cache | Per session | 2 hours | Scoped DataFrame for current user |

Cache TTLs are configurable via `.env`.

---

## Security

- All `/chat` requests require a valid JWT
- SQL is always `SELECT` only — writes are blocked at the validator level
- Queries run on in-memory SQLite — Supabase is never queried directly per chat message
- Rate limiting: 60 requests/minute per user (in-memory, configurable)
- Prompt injection patterns are blocked before reaching the LLM
- `OPTIONS` preflight requests bypass the rate limiter automatically

---

## RAG (Optional)

Place `.txt`, `.md`, or `.rst` files in the `docs/` folder. These are loaded at startup and used to answer general/benchmark questions via semantic retrieval.

If no docs are present, RAG is silently skipped.

---

## System Requirements

### To Run Locally

| Requirement | Minimum | Notes |
|---|---|---|
| **Python** | 3.10+ | Uses `match`, `X \| Y` type hints, `from __future__ import annotations` |
| **RAM** | 512 MB | pandas loads full company DataFrame into memory per session |
| **Disk** | 500 MB | For all pip dependencies |
| **CPU** | Any | No GPU needed — no heavy ML libraries |
| **OS** | Windows / Mac / Linux | No OS-specific code |

### External Services Required

| Service | Required | Purpose |
|---|---|---|
| **Anthropic API key** | Yes | Powers all LLM calls (Claude) |
| **Supabase project** | Yes | Stores survey data + credentials |
| **Tavily API key** | No | Only for external web search questions |
| **Redis** | No | Rate limiter falls back to in-memory |

### For Deployment

| Platform | Requirements |
|---|---|
| **Vercel** | Free tier works — ~300-400 MB deps, under 500 MB limit |
| **Render** | Free tier (512 MB RAM) — may be tight if dataset is large; 1 GB recommended |
| **Any VPS** | 1 GB RAM, Python 3.10+, pip |

### Python Package Versions

```
Python     >= 3.10
FastAPI    == 0.115.6
Uvicorn    == 0.32.1
pandas     == 2.2.3
numpy      == 2.2.0
anthropic  >= 0.50.0
supabase   == 2.10.0
```

### What You Do NOT Need

- Docker
- GPU / CUDA
- Node.js
- Any database installed locally (Supabase is remote, SQLite is in-memory)
- Redis (optional, has fallback)
