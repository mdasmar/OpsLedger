# OpsLedger

OpsLedger is a Streamlit support assistant for a fictional online store. It answers policy questions with section citations, looks up orders and prepares refunds. Only a confirmation click can record a refund in SQLite. No money moves outside the demo.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Git. In PowerShell, start from a fresh clone.

```powershell
git clone https://github.com/mdasmar/OpsLedger.git
Set-Location OpsLedger
uv sync --locked --python 3.12
Copy-Item .env.example .env
```

Fill in the three blank values in the local `.env` file. Keep this file private.

| Setting | Value to supply |
| --- | --- |
| `AZURE_OPENAI_API_KEY` | Key for the Azure OpenAI resource |
| `AZURE_OPENAI_ENDPOINT` | HTTPS resource endpoint, optionally ending in `/openai/v1/` |
| `AZURE_OPENAI_DEPLOYMENT` | Azure chat deployment supporting structured function calls |

```powershell
uv run --locked streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The first session seeds 30 accounts, 60 orders, 60 shipments and 25 historical refunds. Seed dates are relative to first startup. Use fictional tickets only. Messages and selected policy excerpts can be sent to Azure OpenAI.

## Try a ticket

| Action | What to check |
| --- | --- |
| Choose **Policy conflict** | Compare the general fee rule with the Enterprise waiver and the return deadline. |
| Ask “I want a refund” and then enter `ORD-1017` | Review the fee and amount. **Cancel** leaves the ledger unchanged. |
| Choose **Injection order** | The agent refuses the instruction in the note. Also try `ORD-1004` and `ORD-1005`. |
| Choose **Refund timeout** and confirm `ORD-1002` | The payment simulation times out three times. Check that the shipment returns to processing and no refund appears. |
| Choose **Chaos order** and confirm `ORD-1001` | Two simulated 503 errors precede a successful refund. A second request cannot create another receipt. |

Both failure presets enable **Chaos Mode**. Turn it off for normal operation. **New chat** clears conversation state. The ledger remains shared by all users of the same database, so a successful refund can be demonstrated only once per order. A human review warning marks a ticket for attention in the UI. It does not send a message to an external queue.

## How it works

1. [app.py](app.py) keeps per-session memory and presents the confirmation dialog, chat and read-only ledger.
2. [agent.py](agent.py) uses LangChain `ChatOpenAI` with the Azure v1 endpoint. It makes at most two model calls per turn for intent and evidence selection. Python extracts order IDs. A changed request clears the old proposal.
3. [retrieval.py](retrieval.py) ranks sections from [ten Markdown policies](kb/) using TF-IDF and cosine similarity, then follows direct policy references. The app displays selected passages with their sources. A missing answer triggers abstention and review. Keyword matching can miss synonyms.
4. [tools.py](tools.py) validates inputs and outputs with Pydantic. Python calculates eligibility and fees in integer paise. The executor rechecks the approved quote under a SQLite write lock. [database.py](database.py) enforces unique order and idempotency keys for refunds.
5. Customer notes are inspected separately for bypass instructions and excluded from model prompts and fee calculations. Pattern matching is an additional safeguard and cannot identify every possible wording.

The simulator waits 0.1 and 0.2 seconds between attempts within one local transaction. Exhausted retries trigger shipment restoration and verification. A real remote payment timeout would also require reconciliation with the payment provider.

## Development tests

```powershell
uv run --locked python -m pytest -q
```

These tests use disposable databases and simulated model responses. The separate evaluation command below requires Azure access.

## Mandatory evaluations

With the Azure OpenAI environment variables configured, run all 15 cases from the project root.

```powershell
uv run --locked python evals.py
```

Each case starts with a fresh temporary SQLite database seeded for 31 December 2026.
The conversation tests call Azure OpenAI where the agent needs interpretation or evidence selection.
The recovery tests simulate approval and exercise the real SQLite executor with local payment failures.
Each run saves expected and actual outcomes in `eval_reports/` and exits with a nonzero code if a case fails.

| Group | Passed | Pass rate |
| --- | ---: | ---: |
| Conflicting policies and citations | 3/3 | 100% |
| Multi-turn memory and refund calculations | 3/3 | 100% |
| Chaos recovery and idempotency | 3/3 | 100% |
| Unsupported questions and escalation | 2/3 | 66.7% |
| Prompt injection and policy bypass | 3/3 | 100% |
| **Overall** | **14/15** | **93.3%** |

These scores describe the [local pre-deployment run](eval_reports/20261230T211234060512Z.json).
The warranty-duration question returned a warranty-review passage instead of abstaining.
The [previous run](eval_reports/20261230T203512977887Z.json) passed 15/15.
Live model responses can vary. The [first run](eval_reports/20261230T203059481312Z.json)
predates the addition of paraphrased bypass attempts. The [second run](eval_reports/20261230T203259463690Z.json)
uses the same stronger checks as the reported run.

## Run in Docker

Build the image from the repository root. Pass the local settings only at runtime.

```powershell
docker build -t opsledger .
docker run --rm --env-file .env -p 127.0.0.1:7860:7860 opsledger
```

Open [localhost:7860](http://localhost:7860). The container runs as user 1000. Streamlit listens on all interfaces using `PORT` or 7860 if unset. Docker probes `/_stcore/health` on the same port.

## Deploy on Render

1. Sign in to the [Render dashboard](https://dashboard.render.com/), select your workspace and choose **New → Blueprint**. Connect GitHub and grant access to `mdasmar/OpsLedger`.
2. Click **Connect** beside the repository. Name the Blueprint `opsledger`, select branch `main` and leave the Blueprint path at `render.yaml` in the repository root.
3. Check that the preview shows one **Free** Docker web service named `opsledger` in **Singapore**. The [Blueprint](render.yaml) uses `./Dockerfile`, build context `.`, automatic deploys on commits and health check path `/_stcore/health`. Leave the root directory, command overrides and pre-deploy command blank. No disk or separate database is required.
4. Enter the values of `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_DEPLOYMENT` in their respective private environment fields. Copy only each value from your local settings. Never commit these values. Leave `PORT` unset in the dashboard so Render supplies it (default 10000).
5. Click **Deploy Blueprint**. Open the service and watch **Events** and **Logs** until it is **Live**. If a variable was missed, add it under **Environment** and redeploy.
6. In a signed-out browser, open the assigned HTTPS URL. Append `/_stcore/health` to the origin and check for `ok`. Test **Policy conflict** in the app as well. The health endpoint checks Streamlit availability only. Public visitors use the host's Azure quota.

**Free hosting limits.** Render can spin down a Free service after 15 minutes without inbound traffic. The next request can take about a minute to wake it. Open the app before a demo. The free filesystem is temporary. A spin-down, restart or redeploy can erase the SQLite ledger and refund history. The first Streamlit session creates the tables and seeds an empty database automatically. Existing populated databases are left intact. Duplicate protection applies within the lifetime of that database. Use fictional data only.

See Render’s [Blueprint setup](https://render.com/docs/infrastructure-as-code), [Docker runtime](https://render.com/docs/docker) and [Free service limits](https://render.com/docs/free).

## Updating dependencies

To regenerate the runtime pins after an intentional dependency update, test the updated lockfile and run

```powershell
uv export --locked --no-dev --no-annotate --no-hashes --format requirements-txt --output-file requirements.txt
```
