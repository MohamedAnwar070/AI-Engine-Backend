# Perfect Engine — Backend

The Perfect Engine is an orchestration layer. It stores project configuration: LLM prompts, LLM settings, and node definitions. It executes nodes in JavaScript, Python, or HTTP runtimes and routes chat turns through them.

It stores no business records, except documents uploaded for search and the chats themselves. A project that needs data (doctors, tokens, orders) calls its own business API through an `http` node and reads connection values from server environment variables.

## Layout

```
AI-ENGINE-BACKEND/
├── app/
│   ├── main.py              # FastAPI application and lifespan
│   ├── config.py            # Environment-driven configuration
│   ├── schemas.py           # Request/response models
│   ├── services.py          # Projects, nodes, chat orchestration
│   ├── services_llm_providers.py
│   ├── database.py          # MongoDB access
│   ├── auth.py / core/security.py
│   ├── api/routes/          # HTTP routes
│   ├── agent/               # LangGraph workflow, approvals, MCP client
│   ├── share/               # Public chat links and their visitors
│   ├── documents/           # Document upload and search
│   ├── integrations/        # OpenAPI import
│   ├── core/                # LLM catalog, tool router, secrets, rate limit, metrics
│   └── runtime/             # JavaScript pool, Python worker, HTTP executor
├── llm/                     # LiteLLM provider adapter
├── scripts/                 # Operational scripts
├── tests/                   # pytest suite
├── examples/                # Sample project packages (configuration only)
├── env.example              # Environment template
├── Dockerfile
├── requirements.txt
└── start.py                 # Interactive launcher
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy env.example .env
```

Edit `.env`. At minimum set `MONGODB_URL`, `DATABASE_NAME`, and an LLM provider key. See the table below.

## Run

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Or use the interactive launcher:

```powershell
python start.py
```

Health check: `GET /health`. OpenAPI docs: `http://localhost:<port>/docs`.

The Dockerfile and `start.py` default to port 8000. Pick any free port and use it consistently in clients.

## Environment

| Variable | Purpose |
|----------|---------|
| `MONGODB_URL` | Engine database connection |
| `DATABASE_NAME` | Engine database name |
| `LLM_PROVIDER` | `litellm` (default) or `openai` |
| `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, `GITHUB_TOKEN` | Provider keys (set the ones you use) |
| `LLM_KEY_ENCRYPTION_KEY` | Encrypts provider keys stored in the database (falls back to `JWT_SECRET_KEY`) |
| `AUTH_ENABLED`, `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES` | Authentication |
| `DEFAULT_ADMIN_EMAIL`, `DEFAULT_ADMIN_PASSWORD`, `DEFAULT_ADMIN_NAME` | Bootstrap admin user |
| `RATE_LIMIT_ENABLED`, `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS` | Request rate limiting |
| `REDIS_URL` | Shared orchestration backend (in-memory when unset) |
| `NODE_RUNTIME_POOL_SIZE`, `PYTHON_RUNTIME_POOL_SIZE`, `RUNTIME_IDLE_TTL_SECONDS` | Runtime worker pools |
| `NODE_EXECUTION_TIMEOUT_MS`, `NODE_EXECUTION_MAX_RETRIES`, `NODE_EXECUTION_CACHE_TTL_SECONDS` | Node execution behavior |
| `LITELLM_TIMEOUT_SECONDS`, `LITELLM_MAX_RETRIES`, `LITELLM_NUM_FALLBACKS`, `LITELLM_CACHE_TTL_SECONDS` | LLM gateway behavior |
| `CONVERSATION_MESSAGE_LIMIT` | Messages kept per conversation |
| `ALLOWED_ORIGINS` | CORS origins (`*` in development only) |
| `ENVIRONMENT`, `HOST`, `PORT`, `RELEASE_VERSION` | Server settings |

In production, `app/config.py` refuses to boot unless `AUTH_ENABLED`, `JWT_SECRET_KEY`, `REDIS_URL`, and `ALLOWED_ORIGINS` are set appropriately.

## Business connectors (HTTP nodes)

An `http` node calls an external business API. Its URL, headers, and body can reference:

- `{{env:VAR}}`: resolved from the engine's server environment. Use this for base URLs and API keys. A missing variable fails the call closed.
- `{{user.id}}`, `{{user.email}}`, `{{user.name}}`, `{{user.token}}`: the signed-in visitor of a share link, filled in by the engine.
- `{{input_name}}`: filled from the node's inputs. Path segments are URL-encoded. Body or query fields whose value is not supplied are omitted.

Example node configuration:

```json
{
  "method": "GET",
  "url": "{{env:HOSPITAL_API_BASE_URL}}/doctors/{{doctor_id}}/schedule",
  "headers": { "X-API-Key": "{{env:HOSPITAL_API_KEY}}" },
  "query_template": { "date": "{{date}}" }
}
```

The engine stores this configuration only. The connector's database schema, rows, and business rules belong to the business project.

## Main endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness and runtime status |
| POST | `/api/auth/login`, `/api/auth/register` | Accounts (when auth is enabled) |
| GET/POST | `/api/projects` | List or create projects |
| GET/PUT/DELETE | `/api/projects/{project_api_id}` | Read, update, or delete a project |
| GET | `/api/projects/{project_api_id}/export` | Export a project package |
| GET | `/api/projects/{project_api_id}/nodes` | List nodes |
| POST | `/api/nodes` | Create a node |
| PUT/DELETE | `/api/nodes/{node_id}` | Update or delete a node |
| POST | `/api/execute-node` | Run one node with given inputs |
| POST | `/api/chat` | Chat turn through a project's LLM and nodes. Continues a conversation only by its `conversation_id` or the caller's `session_id`; otherwise starts a new one |
| GET | `/api/llm-providers`, `/api/llm-providers/catalog` | LLM provider management |
| GET | `/api/stats`, `/metrics` | Metrics |

Full, interactive reference: `/docs`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

`tests/simple_test.py` is a manual script that needs a running server on port 8000. It times out when no server is running on that port.

## Docker

```powershell
docker build -t perfect-engine-backend .
docker run -p 8000:8000 --env-file .env perfect-engine-backend
```

## Notes

- `services.py` is large (about 2,800 lines) and is the next candidate for splitting by responsibility.
- Historical build reports and the previous README are archived outside the repository.

## Share links, signed-in users and documents

A graph-mode project can be given to people outside the admin app. All of this has screens in the frontend; the code is below.

| Capability | Where |
|---|---|
| Public chat links (`/c/<slug>` in the frontend), limits, end date, on/off | `app/share/`, `app/api/routes/share.py` |
| Signed-in users: a token made by the customer's own backend | `app/share/visitors.py` |
| Document search (PDF, DOCX, TXT, MD, CSV): meaning plus keywords, with page sources | `app/documents/` |
| Tools created from an OpenAPI or Swagger file | `app/integrations/openapi_import.py` |
| Everything waiting for a human decision: `GET /api/approvals` | `app/agent/service.py` |

How a signed link works:

1. Create a link for signed-in users. Keep the signing secret on the customer's server.
2. That server signs a short HS256 token for its logged-in user: `sub` (user id) and `exp` (at most 24 hours) are required; `name`, `email` and `api_token` are optional.
3. It opens `<link address>#token=<user token>`.
4. Tools may use `{{user.id}}`, `{{user.email}}`, `{{user.name}}` and `{{user.token}}`. The engine fills these in. The model never sees them as inputs and cannot change them.

Prefer `Authorization: Bearer {{user.token}}`, so the customer's API checks every call itself. With `{{user.id}}` and one shared key, that API has to trust the engine.

Limits to know:

- Scanned PDFs without text are not read (no OCR).
- Meaning search needs a Gemini or OpenAI provider in the project. Other projects use keyword search.
- Behind a reverse proxy, start uvicorn with `--proxy-headers` and `--forwarded-allow-ips <proxy address>`. Otherwise all visitors look like one address and share the limit of 60 new chats an hour.
- Importing an OpenAPI file from an address makes the server load that address, which can be an internal one. Give the `nodes:write` permission only to people you trust.
- Deleting a link deletes its visitors' files and stored identities. Their conversations stay.
- Uploaded documents and visitor chats are stored in the engine's MongoDB. Deleting a project deletes them.
- Tool code in JavaScript or Python sees only environment variables that start with `TOOL_ENV_`. HTTP tools can use `{{env:NAME}}`, except for the engine's own secrets.

## Graph mode (LangGraph, MCP, approvals)

A project has an `engine_mode`:

- `classic` (default): one tool call per message, the original pipeline.
- `graph`: chat runs through a LangGraph workflow in `app/agent/`.

Graph mode adds:

| Capability | Where |
|---|---|
| Multi-step tool loop with a step limit (`AGENT_MAX_STEPS`, default 6) | `app/agent/graph.py` |
| Supervisor routing to specialist agents (project field `agents`) | `app/agent/supervisor.py` |
| Human approval before nodes flagged `requires_approval` | `approval_gate` in `app/agent/graph.py` |
| Checkpoints in MongoDB (`agent_checkpoints`), thread = conversation id | `app/agent/checkpoint.py` |
| Resume, recover, state and history endpoints under `/api/agent/runs/{conversation_id}` | `app/api/routes/agent.py` |
| MCP client: project field `mcp_servers` | `app/agent/mcp_client.py` |
| MCP server exposing a project's nodes | `app/mcp_server/` |

Graph mode needs a provider that speaks the OpenAI Chat Completions format with bearer auth. Other provider formats are rejected with `graph_mode_no_provider` rather than silently replaced.

Run the engine as an MCP server:

```bash
# stdio, one project
python -m app.mcp_server --project <project_api_id>
# streamable HTTP, any project: POST /mcp/ with
#   Authorization: Bearer <token>   and   X-Project-Id: <project_api_id>
```

A stdio entry in `mcp_servers` starts its command on the engine host, so only trusted administrators should be able to edit projects.

Tests and evidence:

```bash
python -m pytest -q --ignore=tests/simple_test.py      # everything
python -m pytest -q -m integration                      # graph mode; needs local MongoDB
python scripts/verify_frameworks.py                     # versions and graph diagrams, offline
python scripts/live_smoke.py                            # real run against your LLM provider
python scripts/live_smoke.py --claude-code              # same, with Claude via your Claude Code login
```
