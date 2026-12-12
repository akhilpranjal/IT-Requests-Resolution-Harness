# Intake to Resolution

A verified, human-in-the-loop agent workflow for IT service requests.

The model reads a free-text request and proposes what to do. **Code decides whether it is
allowed**, who must approve it, which tools the approver may use, and records every step in
a tamper-evident audit log. OIDC-authorized reviewers can label real requests and add
verified examples to future evaluation runs.


Hosted at: https://it-requests-resolution.streamlit.app/



This is a small, runnable reference implementation of the patterns that make an LLM feature
safe enough to put in front of real users:

| Requirement | How this project does it |
| --- | --- |
| Verification | The model extracts fields and proposes an action. A deterministic policy engine and a verification node can accept, override, or reject the proposal. |
| Permissions | Tools are scoped by role. Enforcement happens at the API boundary and again inside `ToolRegistry.execute`. |
| Human approval | LangGraph `interrupt()` pauses high-risk requests. A reviewer approves, edits, or rejects via `Command(resume=...)`. |
| Audit trail | Append-only JSONL, SHA-256 hash-chained with `prev_hash`. `verify()` detects edits and deletions. |
| Real-request evaluation | With the shared review queue enabled, OIDC-authorized reviewers can label observed requests; reviewed cases join future eval runs. |

It runs with **no API key** by default. A deterministic mock provider produces realistic,
deliberately imperfect extractions so tests and the committed eval baseline work offline.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -e ".[dev]"

# Run the eval suite (offline, no API key)
intake evals --strict

# Run a scripted end-to-end demo in the terminal
intake demo

# Serve the API and the single-page demo UI
intake serve
# open http://localhost:8000
```

The FastAPI UI has four tabs:

- **Workbench** - submit a sample request and watch the seven-stage pipeline, including the
  approval interrupt.
- **Metrics** - the committed eval report, grouped by category and priority.
- **Audit** - recent requests, per-request event timeline, and a "verify chain" button.
- **Permissions** - the live role/tool matrix from the running registry.

### Streamlit demo (public link)

The repository also ships `streamlit_app.py`, the employee-facing request portal and
reviewer workspace. It uses the same `WorkflowService`, policy engine and tools. The
interface focuses on two tasks: **Submit a request** and **Review queue**. Evaluation
metrics, audit details and permission matrices remain available through developer
interfaces rather than the request portal.

```bash
pip install -e ".[ui]"
streamlit run streamlit_app.py
```

A model key configured in Streamlit secrets is used automatically. The app detects Gemini
keys (`AIza...` or `AQ...`) and uses Gemini's OpenAI-compatible endpoint; OpenAI-compatible
endpoints work the same way. If no key is configured, the app falls back to the
deterministic engine so it still runs. Each session caps real-model requests and disables
retries.

This remains a prototype, not a production ITSM system: the requester enters their email
instead of signing in, request history is session-scoped, and the approval role switch in
**Prototype controls** is simulated. The separate reviewer queue uses OIDC and an email
allowlist, but it reviews labels for evaluation; it does not provide a shared approval
inbox or ticketing integration.

The Reviewer workspace is disabled by default. To enable it, configure the `[review]` and `[auth]`
sections in `.streamlit/secrets.toml` (the example file has placeholders), register the
OIDC callback URL with your identity provider, and list reviewer email addresses in
`review.reviewer_emails`. Only allowlisted, signed-in reviewers can see queued request
text or add a corrected case. When enabled, submitted request text and email are written
to the shared SQLite database at `review.database_path`. Choose a persistent, access-
controlled location and configure retention before collecting real user data.

Reviewers can compare the model's extracted labels with corrected expected labels and save
verified real requests as regression cases. The workspace shows the original and verified
labels side by side, plus an evaluation dashboard with quality, routing, latency, cost, and
failure metrics. Running an evaluation uses the currently selected model and may incur
provider costs; the saved mock baseline is shown until a new run is generated.

Reviewed cases are included by subsequent `intake evals` and `POST /evals/run` when they
use the same `REVIEW_DB_PATH`. Use the workspace download button to export reviewed cases
as JSONL. The app does not automatically label requests or promote eval failures.

### Optional LangSmith tracing

LangSmith tracing is opt-in. When enabled, LangGraph sends workflow traces to the configured
LangSmith project ([LangGraph tracing setup](https://docs.langchain.com/langsmith/trace-with-langgraph))
so model and workflow stages can be inspected with their timing and run
structure. Inputs and outputs are hidden by default because request text may contain personal
or security-sensitive details. This is tracing, not an online quality evaluator; the local
120-case suite and its CI thresholds remain the evaluation gate.

For a local API/CLI run, set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and optionally
`LANGSMITH_PROJECT` in `.env`. For Streamlit, configure the `[langsmith]` section in
`.streamlit/secrets.toml` with `enabled = true` and a LangSmith API key. Never commit the
key. If tracing is enabled without a key, the Streamlit app reports the configuration error
and disables tracing. CI leaves tracing off.

To deploy on **Streamlit Community Cloud**:

1. Push the repository to GitHub (this repo is already public).
2. Open <https://share.streamlit.io>, sign in, and choose **New app**.
3. Select the repository, branch `main`, and main file `streamlit_app.py`.
4. Add a model key in **App settings → Secrets** using `.streamlit/secrets.toml.example`.
   Leave secrets empty for a deterministic-only demo.
5. Deploy. The root `requirements.txt` installs `-e .` plus Streamlit.

Each Streamlit session gets its own in-memory checkpointer and a temporary audit directory.
The optional review queue is shared across sessions through SQLite. Streamlit Community
Cloud's local filesystem is not a durable database; use a host with a persistent volume
and set `REVIEW_DB_PATH` there if reviewed requests must survive restarts.

### Docker

```bash
docker compose up --build
# open http://localhost:8000
```

The image runs as a non-root user, writes audit/checkpoint state to a named volume, and has
a `/healthz` healthcheck. To use a real model:

```bash
LLM_PROVIDER=openai \
LLM_API_KEY=sk-... \
LLM_MODEL=gpt-4o-mini \
docker compose up --build
```

---

## How it works

```text
                       +-----------------------------+
  request + X-Role --> |  FastAPI: role enforcement  |
                       +--------------+--------------+
                                      |
                                      v
  +-----------------------------------------------------------------------+
  | LangGraph                                                             |
  |                                                                       |
  |  receive --> extract --> policy --> propose --> verify --> approval   |
  |                 |           |          |          |          |        |
  |              model       code       model       code       human      |
  |                 |           |          |          |          |        |
  |                 +-----------+----------+----------+----------+        |
  |                                      |                                |
  |                                      v                                |
  |                                  execute --> tools (role-scoped)      |
  +-----------------------------------------------------------------------+
                                      |
                                      v
                       hash-chained audit log (every step)
```

### The seven stages

1. **receive** - normalize the requester and text. The authenticated email is authoritative.
2. **extract** - the model returns only `ExtractedRequest`: category, priority, summary,
   optional item/application/asset ID, and a confidence score. It cannot choose a route,
   risk level, approver, or tool.
3. **policy** - `decide_policy()` maps those fields to an allowed action set, a default
   action, a route, a risk level, and the minimum approver role. This is pure Python and
   fully unit-tested.
4. **propose** - the model proposes one action from the allowed set, with a rationale and
   confidence. The mock provider sometimes proposes the semantically obvious action even
   when policy forbids it, so verification has something real to catch.
5. **verify** - code checks the proposal against policy and tool permissions. It can
   override to the policy default, require a named application before granting access,
   require a laptop before provisioning, or fall back to a ticket when the required role
   cannot execute the tool.
6. **approval** - if the policy requires a human, the graph calls `interrupt(payload)`.
   The request is durably paused. A reviewer with sufficient rank resumes it with
   `approve`, `edit`, or `reject`. Auto-approved requests execute as `SYSTEM`.
7. **execute** - the tool registry executes the final action with the approving role. Tool
   errors never crash the workflow; they fall back to a ticket and are recorded.

### Verification in practice

The model is a good parser and a bad authority. It is allowed to say:

```json
{"action": "provision_laptop", "rationale": "Hardware request", "confidence": 0.91}
```

It is not allowed to decide that laptop provisioning is approved, that the requester is an
admin, or that `grant_access` may run without a named application. Those decisions live in
`policy.py`, `graph.py`, and `tools.py`.

### Permissions

| Tool | Employee | Reviewer | Admin | System |
| --- | :---: | :---: | :---: | :---: |
| `lookup_employee` | yes | yes | yes | yes |
| `check_asset_inventory` | - | yes | yes | yes |
| `reset_vpn_session` | - | yes | yes | yes |
| `reset_password` | - | yes | yes | yes |
| `provision_laptop` | - | yes | yes | yes |
| `grant_application_access` | - | yes | yes | - |
| `escalate_to_security` | - | - | yes | yes |
| `create_ticket` | yes | yes | yes | yes |
| `route_to_team` | - | yes | yes | yes |
| `notify_requester` | yes | yes | yes | yes |

The API uses `X-Role: employee | reviewer | admin` as a stand-in for SSO/JWT. The role is
checked twice: when the request enters the API, and when a tool is executed. A reviewer
cannot approve an admin-only request, and a role cannot execute a tool outside its row.

### Audit trail

Every event is a JSON line:

```json
{
  "event_id": "...",
  "request_id": "req_...",
  "timestamp": "...",
  "actor": "reviewer",
  "role": "reviewer",
  "event_type": "approval_resolved",
  "payload": {"approval": {"decision": "approve", "...": "..."}},
  "prev_hash": "<hash of the previous event>",
  "hash": "<sha256(prev_hash + canonical event body)>"
}
```

`intake audit --verify` walks the chain and reports the first broken index if any event was
edited, deleted, or replaced. The API exposes the same check at `GET /audit/verify`.

### Reviewing real requests for evaluation

```text
real request --> shared review queue --> human verifies/corrects labels
                                           |
                                           v
                                    reviewed eval case
                                           |
              CLI / API / Review tab eval run includes this case
```

This is an explicit human-labeling workflow, not an automatic online judge. A reviewer can
mark a request reviewed without adding it, or correct its extracted fields and save it as an
eval case. The expected policy decision is generated from the corrected fields using the
deterministic policy engine. Only saved, human-reviewed cases are added to later runs.
The existing synthetic baseline remains separate. Eval failures are reports; they are not
automatically copied back into the dataset.

---

## Eval results

Committed baseline: **120 synthetic labeled requests**, provider `mock / heuristic-v1`,
seed `7`. Run with `intake evals --strict`.

| Metric | Value |
| --- | ---: |
| Extraction field accuracy | **99.7%** |
| Extraction exact match | **98.3%** |
| Policy-decision accuracy | **98.3%** |
| Correct routing rate | **98.3%** |
| Correct action rate | **99.2%** |
| Approval-gate accuracy | **93.3%** |
| Risk accuracy | **93.3%** |
| Verification override rate | **6.7%** |
| Execution success rate | **100%** |
| Fallback ticket rate | **0.0%** |
| Auto-resolution rate | **33.3%** |
| P50 latency | **34.4 ms** |
| P95 latency | **53.9 ms** |
| P99 latency | **145.2 ms** |
| Cost per request | **$0.000158** |
| Policy-engine sanity | **100%** |

Notes:

- Latency and cost are measured from the real graph execution. With the mock provider, cost
  is estimated from token counts using the configured price table. With an OpenAI-compatible
  provider it uses the usage returned by the API.
- `policy_engine_sanity` is 100% by construction: the dataset's expected decisions are
  generated by the same policy engine. It is a consistency check, not a model score.
- The remaining 9 failures are useful: 7 are low-confidence "other/onboarding/catalog"
  requests that correctly require human review but differ from the gold low-risk label, 1 is
  the VPN-login phrasing, and 1 is a software-license question. This keeps the eval honest
  instead of tuning the dataset to a perfect score.

### Switching to a real model

Any OpenAI-compatible endpoint works (OpenAI, Azure OpenAI, Gemini, Groq, Ollama, vLLM).
For Gemini, use its OpenAI-compatible endpoint and a Gemini model:

```bash
export LLM_PROVIDER=google
export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export LLM_API_KEY=AIza...   # or AQ...
export LLM_MODEL=gemini-2.5-flash
intake evals
```

The graph, policy, permissions, approvals, audit log and eval harness are unchanged. Only
the two model calls move.

In the Streamlit app, a key configured in Streamlit secrets is used automatically.
Gemini keys (`AIza...` or `AQ...`) are detected and routed to its OpenAI-compatible
endpoint. The example file is `.streamlit/secrets.toml.example`:

```toml
[llm]
provider = "gemini"
api_key = "your-gemini-key"
model = "gemini-2.5-flash"
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
```

If no key is present, the app shows an optional **Connect a model** field in the sidebar
and otherwise runs the deterministic engine.

The environment variables above still work for local runs and the FastAPI app.

### Configuration

Settings are environment-backed and validated at startup (`.env.example` lists defaults).

| Variable | Default | Purpose |
| --- | ---: | --- |
| `LLM_PROVIDER` | `mock` | `mock`, `openai` or `gemini`/`google` |
| `LLM_MODEL` | provider default | Model name sent to the endpoint |
| `LLM_BASE_URL` | provider default | Any OpenAI-compatible base URL |
| `LLM_API_KEY` | empty | Required by real providers |
| `LLM_TIMEOUT_S` | `30` | Per-call HTTP timeout |
| `LLM_JSON_MODE` | `true` | Request JSON response format |
| `MAX_LLM_RETRIES` | `1` | Retries for invalid model output |
| `CONFIDENCE_THRESHOLD` | `0.75` | Below this, verification forces review |
| `REQUEST_MAX_CHARS` | `4000` | Request length limit |
| `DATA_DIR` | `data` | Audit, checkpoint and eval artifacts |
| `LLM_INPUT_COST_PER_MTOK` | `0.15` | Cost metric input price |
| `LLM_OUTPUT_COST_PER_MTOK` | `0.60` | Cost metric output price |

Invalid values (negative prices, out-of-range thresholds, zero timeouts) fail fast with a
clear `ValueError` instead of surfacing later during a request.

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Provider, model and version. |
| `GET` | `/` | Single-page demo UI. |
| `GET` | `/demo/samples` | Five scripted demo requests. |
| `POST` | `/requests` | Submit a request. `202` means approval is required. |
| `GET` | `/requests` | Recent request summaries from the audit log. |
| `GET` | `/requests/{id}` | Current state, interrupt payload and resolution. |
| `POST` | `/requests/{id}/approval` | Approve, edit or reject. Reviewer/admin only. |
| `GET` | `/audit/verify` | Validate the full hash chain. |
| `GET` | `/audit/{id}` | Event timeline for one request. |
| `GET` | `/tools` | Tool metadata and role matrix. |
| `GET` | `/evals/report` | Committed eval report. |
| `POST` | `/evals/run` | Run evals (admin only). |

Example:

```bash
curl -s localhost:8000/requests \
  -H 'Content-Type: application/json' \
  -H 'X-Role: employee' \
  -d '{"requester_email":"leo@example.com","text":"My VPN keeps dropping and I cannot connect. This is blocking my work."}'
```

The response contains `status: "pending_approval"` and the interrupt payload. Resume it:

```bash
curl -s localhost:8000/requests/<request_id>/approval \
  -H 'Content-Type: application/json' \
  -H 'X-Role: reviewer' \
  -d '{"decision":"approve","reviewer":"sam.reviewer"}'
```

---

## Development

```bash
pip install -e ".[dev]"

pytest                 # 117 tests: policy, audit, permissions, graph, API, evals, Streamlit and review
ruff check .
ruff format --check .
intake evals --strict  # CI gate: extraction/policy/routing >= 85%
```

Project layout:

```text
streamlit_app.py      Streamlit entry point, request review queue and OIDC gate
requirements.txt      Streamlit Cloud install file (-e . plus Streamlit)
.streamlit/
  config.toml         light theme and palette for the demo
  secrets.toml.example  documented shared-key template (the real file is gitignored)
src/intake_resolution/
  api.py              FastAPI app, role dependencies, endpoints
  service.py          one owner for the graph, audit, tools and eval runs
  graph.py            LangGraph workflow, verification, approval, execution
  policy.py           deterministic routing / risk / approver rules
  tools.py            role-scoped tool registry and demo implementations
  audit.py            append-only hash-chained audit log
  llm.py              MockProvider + OpenAI-compatible provider
  review.py           Shared SQLite request queue and human-reviewed eval cases
  models.py           small model-facing schemas and domain types
  cli.py              serve, demo, evals, submit, resume, audit, tools
  static/index.html   self-contained FastAPI demo UI (no build step)
  evals/
    dataset.py        deterministic 120-case synthetic generator
    runner.py         real-graph eval execution and metrics
data/
  eval_cases.jsonl    committed labeled dataset
  eval_report.json    committed baseline report
runtime/
  review_queue.sqlite shared, opt-in request review database (do not commit)
tests/                offline tests
```

### Design choices

- **No frontend build step.** One HTML file is served by FastAPI. It keeps the demo
  inspectable and the deploy surface tiny.
- **Two model calls, not an agent loop.** Extraction and proposal are separate, schema-bound
  calls. The control plane is deterministic graph code, which is easier to test and explain
  than a free-running tool-using agent.
- **SQLite checkpoints in the app, memory checkpoints in tests.** The interrupt survives a
  process restart in the real app, while tests stay fast and isolated.
- **Audit is append-only by design.** There is no update or delete method. Tampering is
  detected rather than prevented at the filesystem level; production would ship the chain to
  immutable storage.
- **The mock is deliberately imperfect.** A perfect mock would make the eval suite
  meaningless. The current heuristic creates realistic overrides, low-confidence reviews and
  ambiguous classifications.

### Deploying to a cloud host

For a **free public demo**, Streamlit Community Cloud is the shortest path; see the
Streamlit section above. The FastAPI app is a container-friendly service:

The container listens on `$PORT`-compatible port `8000` and needs a writable directory for
audit/checkpoints. Any container host works:

- **Render / Railway / Fly.io**: deploy the Dockerfile, set `LLM_PROVIDER=mock` for a demo
  or the OpenAI variables for a real model, and mount a persistent volume at `/app/runtime`.
- **Google Cloud Run**: `gcloud run deploy intake --source . --port 8000 --allow-unauthenticated`.
  Cloud Run's filesystem is ephemeral; use a mounted volume or external storage if audit
  history must survive revisions.
- **AWS ECS / Fargate**: push the image to ECR and run it behind an ALB. Point
  `DATA_DIR` at an EFS mount for durable audit/checkpoint state.

### Limitations

- `X-Role` is a demo stand-in for authentication. Production would derive the role from a
  verified JWT/SSO session.
- The demo tools are in-memory. They show permission boundaries, not real ITSM integrations.
- The audit chain detects tampering but does not prevent it. Production would also write to
  an append-only store and ship hashes to a separate system.
- The eval dataset is synthetic and small. The numbers demonstrate the harness and the
  failure loop, not model quality on production traffic.

---

## Why this is a good AI-engineer portfolio project

Most agent demos show a model calling tools. This one shows the parts that decide whether an
agent is safe to ship:

- the model is constrained to a small schema;
- policy and permissions are code, not prompt text;
- risky actions pause for a human with the right role;
- every decision is auditable and tamper-evident;
- eval failures become permanent tests.

That is the difference between "the model can do it" and "the system can be trusted to do
it."
