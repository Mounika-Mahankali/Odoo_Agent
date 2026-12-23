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

4. Upload or select an RFP in the UI, choose **Prepare locally redacted preview**, edit out any missed personal details, and check the consent box before choosing **Extract requirements**. Only edit the text below the generated source markers; the API validates those markers internally to keep extracted wording tied to the correct input block.

E-mail addresses and phone numbers are masked first. Names are then masked locally:

- spaCy marks candidate person and organisation names. A candidate is kept when every word in it is ordinary vocabulary. That vocabulary is learned from the indexed Odoo documentation and from the RFP's own lowercase prose, so business phrases such as "Sales Orders" or "Internal Orders" are not masked. Acronyms the RFP defines from ordinary words, such as "Master Data Management (MDM)", are kept too.
- Capitalised words that match parts of e-mail addresses in the RFP (for example `firstname.lastname@client.com`) are always masked, even when spaCy misses them.
- Every occurrence of a masked name is replaced, and placeholders such as `[ORG_3]` are numbered the same way on every run.
- The preview lists what was masked and what was kept. To unmask a product or term masked by mistake, add it to **Never mask these terms** and rebuild the preview.
- The placeholder-to-name map is stored locally with the extraction and used only to show the original wording in the UI. It is never sent to Groq.

Automated redaction can miss sensitive details, so edit the preview before consenting. The exact edited preview is what the extraction request receives. Source markers must stay intact. The original document and extracted text remain in the local PostgreSQL/storage services. If no Groq key is configured, intake and text extraction still work but requirement extraction stays disabled. Extraction splits an RFP into smaller page batches and sends one Groq request per batch, so a 15-page RFP may use around 8–10 requests and take a few minutes. Groq's free tier is rate-limited (currently 10 requests/minute, 100/day and 8,000 tokens/minute for this model); a large RFP may need to be retried later. Check Groq's current [rate limits](https://console.groq.com/docs/rate-limits).

The extraction creates draft items with verbatim source wording, confidence, review flags and a pending review status. Each item's wording must appear word for word in the redacted source; anything else is set aside under **Model output not found word-for-word in the RFP** for the consultant to check. Lists are split into one item per element, with the list heading kept as the item's module, and items are numbered in document order.

Each item gets one routing kind. The kinds describe what a statement is for in a bid, so they apply to any RFP; module and process names stay in the RFP's own words.

| Kind | Used for |
|---|---|
| `requirement` | Something the delivered system must do or be. `requirement_type` is one of functional, technical, integration, reporting, security, data_migration or non_functional. |
| `pain_point` | A current problem. The model drafts a `derived_requirement` ("The solution must ..."), which the consultant edits and approves. |
| `service_requirement` | Vendor work that is not a system feature, such as training, support, hosting operations or handover. |
| `project_context` | Background, objectives and organisation structure. |
| `commercial_term` | Contract, pricing format, legal and confidentiality terms. |
| `submission_instruction` | Deadlines, contacts, format, language, currency and the evaluation process. |
| `response_content_request` | Sections or documents the proposal itself must contain. |
| `possible_coverage_gap`, `unclassified` | Items that need the consultant to set a kind or reject them. |

Consultants can edit, approve or reject items, approve all pending requirements and pain points at once, and add items the extraction missed. Only **approved** `requirement` and `pain_point` items are prepared for the Odoo documentation comparison; a pain point is compared using its derived requirement. Extraction does not decide whether Odoo supports a requirement.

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
- Official Odoo documentation pages and chunks are stored in PostgreSQL. `odoo_doc_chunks.page_id` links each chunk to its source page.
- Semantic retrieval uses a hosted embedding API; no model files are downloaded into the containers. The default provider is Cohere's `embed-english-light-v3.0` trial API, which returns 384-dimensional vectors. PostgreSQL with pgvector stores the vectors. Trial usage has provider limits. Hugging Face is also configurable but hosted inference can require billing verification or credits.

### Build semantic search vectors

1. Create a free Cohere trial API key and set it as `COHERE_API_KEY` in `.env`. Keep `EMBEDDING_PROVIDER=cohere`.
2. Recreate the database and API containers with pgvector enabled:

   ```powershell
   docker compose up --build -d db api ui
   ```

3. Load the already crawled and chunked files into PostgreSQL (repeat this after updating the crawl or chunks):

   ```powershell
   docker compose exec api python -m api.odoo_docs_ingest
   ```

4. Create embeddings. This command resumes on retry, only submits chunks without vectors for the configured provider/model, and paces Cohere batches under its trial token-per-minute cap:

   ```powershell
   docker compose exec api python -m api.odoo_docs_embed
   ```

5. In the comparison workspace, choose **Search Odoo documentation for evidence**. Each comparison item is embedded through Cohere and searched against the stored vectors and PostgreSQL full-text index. The top semantic and keyword lists are merged with Reciprocal Rank Fusion (RRF). Keyword candidates must overlap at least two indexed query terms when three or more are present, reducing results that match only one generic word. `comparison_status` is a retrieval label only: `retrieval_candidate` means the first fused passage's semantic score meets `ODOO_EVIDENCE_MIN_SCORE` (default `0.35`); `weak_retrieval_similarity` is below it; `keyword_only_match` has no semantic match; and `no_retrieved_match` has no results. The best semantic score across the semantic shortlist is retained separately as `best_semantic_score`. These statuses do not classify Odoo fit. Lower scoring passages remain available for inspection. Candidate-list sizes, returned evidence count, and RRF constant can be changed with `ODOO_SEMANTIC_CANDIDATE_LIMIT`, `ODOO_KEYWORD_CANDIDATE_LIMIT`, `ODOO_EVIDENCE_RETURN_LIMIT`, and `ODOO_RRF_K`.

## Tests

The tests run offline: a stub replaces the Groq client, and redaction uses the local spaCy model in the API image. From the project folder (PowerShell):

```powershell
docker compose run --rm --no-deps -e PYTHONPATH=/src -v "${PWD}:/src" -w /src --entrypoint sh api -c "pip install --user -q -r requirements-dev.txt && python -m pytest -q tests"
```
