# Odoo Pre-Sales RFP Agent — Phase 1

The current increment implements RFP intake and consultant-reviewable requirement extraction with a Streamlit UI, FastAPI backend, PostgreSQL, local name/contact redaction, and Groq-hosted GPT-OSS 120B. Odoo documentation retrieval, fit classification, effort estimates, and proposal drafting remain later workflow stages.

The knowledge base will use official Odoo 20 documentation only. Past RFPs, proposals, and project estimates are intentionally excluded as reference sources.

## Run with Docker Compose

Requires Docker Desktop or Docker Engine with the Compose plugin.

```powershell
docker compose up --build -d
```

Open [http://localhost:8501](http://localhost:8501). To inspect service startup and health:

```powershell
docker compose ps
docker compose logs -f api
```

## Enable requirement extraction

1. Copy `.env.example` to `.env` if you have not already done so.
2. Create a GroqCloud API key and set `GROQ_API_KEY` in `.env`. The default model is `openai/gpt-oss-120b`; `GROQ_MODEL` can be changed there if needed.
3. Recreate the API service so it receives the new environment value:

   ```powershell
   docker compose up --build -d api ui
   ```

4. Upload or select an RFP in the UI, choose **Prepare locally redacted preview**, edit out any missed personal details or correct false redactions, and check the consent box before choosing **Extract requirement candidates**. Only edit the text below the generated source markers; the API validates those markers internally to keep extracted wording tied to the correct input block.

Names detected by the local spaCy model and email/phone patterns are redacted before the extraction request. Automated redaction can miss sensitive details, so edit the preview to further redact them before consenting. The exact edited preview is what the extraction request receives. Do not restore real personal details while correcting a false redaction; use a neutral label such as `[CUSTOMER]`. Source markers must stay intact. The original document and extracted text remain in the local PostgreSQL/storage services. If no Groq key is configured, intake and text extraction still work but requirement extraction stays disabled. Extraction splits an RFP into smaller page batches and sends one Groq request per batch, so a 15-page RFP may use around 8–10 requests and take a few minutes. Groq's free tier is rate-limited (currently 10 requests/minute, 100/day and 8,000 tokens/minute for this model); a large RFP may need to be retried later. Check Groq's current [rate limits](https://console.groq.com/docs/rate-limits).

The extraction creates draft candidate records with full source wording, confidence, and a pending review status. Requirement wording is checked against the redacted source text and is not intended to be summarized or paraphrased. Consultants can edit, approve, or reject candidates in the UI. Extraction does not determine whether Odoo supports a requirement and does not generate a proposal yet.

The UI is published for browser access, FastAPI stays on the internal Compose network, and PostgreSQL is bound to localhost for local database tools. For a trusted local network, set `$env:RFP_HOST = "0.0.0.0"` before `docker compose up -d`; the application currently has no login, so do not expose it directly to the public internet.

PostgreSQL is available to local tools such as pgAdmin at `127.0.0.1:5433` only. Use maintenance database `odoo_agent`; the host port can be changed with `POSTGRES_HOST_PORT`.

## Storage

- PostgreSQL database `odoo_agent` stores RFP metadata, extracted text, sections/references, and later workflow results across the other phases.
- Original uploads are visible in the local `data/uploads/` folder and are excluded from Git.
- The persistent volume `ai_agents_postgres_data` stores PostgreSQL data.
- Startup migrates any records from the earlier SQLite prototype into PostgreSQL.
- Startup also copies any records from the previous PostgreSQL database `rfp_agent` into `odoo_agent`; the legacy database is left intact for rollback.
- Existing uploaded originals were copied out of the former Docker volume into `data/uploads/`; the old `ai_agents_rfp_data` volume is left untouched as a backup.

`docker compose down` keeps the PostgreSQL volume and local uploads. `docker compose down -v` deletes the PostgreSQL volume; the ignored local upload files remain in `data/uploads/`.

Set `POSTGRES_PASSWORD` in a local `.env` file before sharing or deploying beyond local development. The Compose fallback password is only for local development.

## Current stack and next stages

- FastAPI exposes health, upload, list, detail, original-file download, requirement extraction, and requirement review endpoints.
- Streamlit is a temporary UI client of the API.
- PyMuPDF and python-docx extract uploaded RFP text. Scanned PDF OCR is not included yet.
- PostgreSQL database `odoo_agent` is the source of truth for RFPs and extracted requirements. Each RFP has one row in `rfp_requirement_extractions`; its complete candidate list is stored in a JSONB `requirements` field. Existing per-requirement rows are bundled during startup migration.
- Groq's GPT-OSS 120B JSON output is validated locally with Pydantic before candidates are stored. It runs only after the user reviews and approves the locally redacted preview. Groq states inference inputs/outputs are not retained by default, but they may be logged temporarily for reliability or abuse monitoring; an organization can enable zero data retention in Groq settings. See [Groq data handling](https://console.groq.com/docs/your-data).
- Qdrant and embeddings will be added for official Odoo documentation retrieval. Documentation retrieval and Odoo fit classification are not implemented yet.
