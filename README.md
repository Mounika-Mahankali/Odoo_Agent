# Odoo Pre-Sales RFP Agent â Phase 1

The current increment implements RFP intake, consultant-reviewable requirement extraction, and Odoo documentation search (query rewriting, hybrid retrieval and reranking) with a Streamlit UI, FastAPI backend, PostgreSQL with pgvector, local name/contact redaction, Groq-hosted GPT-OSS 120B and Cohere embeddings and reranking. Fit classification, effort estimates and proposal drafting remain later workflow stages.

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
2. Choose the AI provider with `LLM_PROVIDER` in `.env`:
   - `groq` (default, free tier): create a GroqCloud API key and set `GROQ_API_KEY`. The default model is `openai/gpt-oss-120b` (`GROQ_MODEL`).
   - `openai` (paid): set `OPENAI_API_KEY` and `OPENAI_MODEL` (default `gpt-5.4-mini`; use any chat model your OpenAI account offers). There are no daily model allowances, so pacing defaults to `OPENAI_TOKENS_PER_MINUTE=200000` and `OPENAI_BATCH_DELAY_SECONDS=0`; lower them if OpenAI returns rate-limit errors for your account tier. Groq fallback models are not used.

   Both are called through the OpenAI SDK, so every step (extraction, query rewriting, classification, estimates, question merging, proposal writing) uses the chosen provider; the UI names it in the consent text. Embeddings and reranking stay on Cohere. Run `docker compose up -d api ui` after changing `.env`. Classifications and estimates record the model that produced them; cached results are kept when the provider changes. In JSON mode, a request whose messages never mention JSON gets "Answer in JSON." appended (OpenAI requires the word).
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

Automated redaction can miss sensitive details, so edit the preview before consenting. The exact edited preview is what the extraction request receives. Source markers must stay intact. The original document and extracted text remain in the local PostgreSQL/storage services. If no Groq key is configured, intake and text extraction still work but requirement extraction stays disabled. Extraction splits an RFP into smaller page batches and sends one Groq request per batch, so a 15-page RFP may use around 8â10 requests and take a few minutes. Groq's free tier is rate-limited (currently 10 requests/minute, 100/day and 8,000 tokens/minute for this model); a large RFP may need to be retried later. Check Groq's current [rate limits](https://console.groq.com/docs/rate-limits).

The extraction creates draft items with verbatim source wording, confidence, review flags and a pending review status. Each item's wording must appear word for word in the redacted source; anything else is set aside under **Model output not found word-for-word in the RFP** for the consultant to check. Lists are split into one item per element, with the list heading kept as the item's module, and items are numbered in document order. When the list sits inside a sentence ("Automate repetitive tasks such as invoicing, payroll and procurement to reduce manual work"), the element alone ("invoicing") loses the verb and purpose; code rebuilds the sentence with the list replaced by that element ("Automate repetitive tasks such as invoicing to reduce manual work"), using only the RFP's words. That sentence is what is compared with Odoo and shown in the proposal; lists laid out as tables or Title Case rows keep their own wording.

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

- FastAPI exposes health, upload, list, detail, original-file download, requirement extraction and review, documentation search, classification and classification review endpoints. Search and classification run as background jobs.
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

3. Chunk the crawled pages and load them into PostgreSQL (repeat this after updating the crawl):

   ```powershell
   docker compose exec api python -m api.odoo_docs_chunker
   docker compose exec api python -m api.odoo_docs_ingest
   ```

   Text decoded with the wrong character set (for example `Ã¢â¬â` instead of `â`) is repaired with `ftfy` during chunking and ingest. Chunk IDs hash the chunk text, so ingest removes a page's chunks that the chunk file no longer produces; changed chunks then need new embeddings. Ingest also derives each page's documentation area, category, app and localisation country from its URL (`applications/<category>/<app>/...`, `.../*_localizations/<country>/...`).

4. Create embeddings. This command resumes on retry, only submits chunks without vectors for the configured provider/model, and paces Cohere batches under its trial token-per-minute cap:

   ```powershell
   docker compose exec api python -m api.odoo_docs_embed
   ```

5. In the comparison workspace, check the **Client countries for localisation docs**, then choose **Search Odoo documentation**. The search runs as a background job in the API and the page shows its progress.

### How the documentation search works

Nothing in the search is specific to one RFP or one ERP vendor's vocabulary. The app catalog, the localisation countries and the documentation areas are all read from the indexed documentation.

1. **Countries.** The client's countries are detected by matching the RFP text against the localisation countries the documentation has pages for, then saved on the RFP. The consultant can change them. Localisation pages for other countries are never returned.
2. **Query rewriting (Groq).** Approved requirements are sent in batches with the app catalog derived from the docs. For each one the model writes up to three searches in Odoo's own terminology (for example, other vendors' "info records" become vendor pricelists) and suggests up to three catalog apps. Rewrites are cached per requirement wording, so repeating a search spends no LLM quota.
3. **Retrieval.** The requirement wording (prefixed with its RFP module) and each rewrite are searched semantically (pgvector, Cohere embeddings) and by keyword (PostgreSQL full text). Functional requirements search only `applications/` pages; technical, integration, security, data-migration and non-functional ones also search `administration/` and `developer/`. Legal and contributor pages are never searched.
4. **Fusion.** All result lists are merged with Reciprocal Rank Fusion; passages from a suggested app get one extra first-place vote.
5. **Reranking (Cohere `rerank-v3.5`).** The top `ODOO_RERANK_CANDIDATES` passages are reranked against the requirement plus its Odoo-terminology rewrite (`ODOO_RERANK_QUERY=expanded`), and the best `ODOO_EVIDENCE_RETURN_LIMIT` are kept. Trial keys allow about 10 rerank calls a minute, so about 80 requirements take about 8 minutes.

`comparison_status` labels the best passage: `strong_match`, `possible_match`, `weak_match` or `no_match`, using `ODOO_RERANK_STRONG_SCORE` and `ODOO_RERANK_POSSIBLE_SCORE` (or `ODOO_EVIDENCE_MIN_SCORE` for cosine similarity when reranking is off). These are retrieval labels for review, not standard-versus-custom decisions.

### Measure search quality

`evals/odoo_retrieval_eval.jsonl` holds generic ERP requirements labelled with the Odoo apps whose documentation should answer them. The evaluation reports how often the top result (hit@1) or any of the top five (hit@5) comes from a correct app, for each pipeline variant:

```powershell
docker compose run --rm --no-deps -e PYTHONPATH=/src -v "${PWD}:/src" -w /src --entrypoint python api -m api.retrieval_eval evals/odoo_retrieval_eval.jsonl --variants baseline,filters,rewrite,rerank,full --countries india --rewrite-cache evals/rewrites.cache.json
```

Results on 23 December 2026 (48 requirements, country India, Odoo 20.0 docs after the text repair):

| Variant | hit@1 | hit@5 | MRR |
|---|---|---|---|
| baseline (original wording, no filters) | 0.65 | 0.85 | 0.73 |
| + area and localisation filters | 0.73 | 0.85 | 0.77 |
| + query rewriting | 0.83 | 0.94 | 0.88 |
| filters + reranking, no rewriting | 0.58 | 0.83 | 0.68 |
| **full** (filters + rewriting + reranking on the expanded query) | **0.88** | **1.00** | **0.91** |
| full, reranking on the original wording | 0.73 | 0.92 | 0.80 |

Reranking against raw RFP wording made results worse, so items without a rewrite are not reranked. Three of the six full-pipeline misses returned arguably correct pages ("Manage vendor bills", "Approval rules", "Learning"); their labels were widened afterwards. Top rerank scores overlap between right and wrong apps (medians 0.64 and 0.54), so the match labels describe evidence relevance, not whether the app is right.

Re-run it after changing the knowledge base, prompts or search settings. Add labelled lines to the eval file whenever a real RFP shows a search miss.

### Classify: standard Odoo or custom

After the search, choose **Classify requirements** in section 4. A background job sends each searched requirement, together with its retrieved passages, to Groq. The model must answer from those passages only and return one fit:

| Fit | Meaning |
|---|---|
| `standard` | Covered out of the box by the cited app |
| `configuration` | Covered by settings, rules or master data, no code |
| `partial` | Mostly covered; the stated gaps need extra work |
| `custom` | Needs custom development |
| `third_party` | Handled by another system or an integration |
| `not_software` | A service, process or hardware item, not an Odoo feature |
| `needs_review` | The passages do not settle it |

Grounding rules, checked in code rather than trusted from the model:

- A covered fit (`standard`, `configuration`, `partial`) must quote at least one passage word for word (at least four words; `...` may join pieces of the same passage in order). If no quote matches, the verdict becomes `needs_review` and the check is listed in the inspector.
- Apps must exist in the documentation catalog; others are dropped.
- Community or Enterprise edition is only stated when a cited passage says so; otherwise it is `unknown`.

Every verdict starts as **pending review**. The consultant can change the fit, approve or reject it and add a note; their fit becomes the item's `fit_status`. Bulk approval is offered only for verdicts with confidence of 0.8 or more and no failed checks. A classification is reused until the requirement wording or its evidence changes; it is then marked out of date and reclassified on the next run (or tick **Classify all again**). Search and classification jobs for one RFP cannot run at the same time.

Requests are packed to stay under `ODOO_CLASSIFY_MAX_REQUEST_TOKENS` and paced to `GROQ_TOKENS_PER_MINUTE` (8,000 on the free tier); each passage is trimmed to `ODOO_CLASSIFY_PASSAGE_CHARS`. A requirement with five passages uses about 2,000 tokens, so on the free tier 80 requirements take about 20 minutes, and the daily Groq quota limits how many RFPs can be classified per day.

**Groq free-tier limits.** Each Groq model has its own daily allowance (200,000 tokens a day for `openai/gpt-oss-120b`), and one RFP from extraction to proposal needs roughly 300,000â400,000 tokens. When the allowance runs out, the job stops with a quota message; finished items are kept, and starting it again continues with the rest. After changing `GROQ_API_KEY` in `.env`, run `docker compose up -d api` so the API picks it up. Switching to smaller models is possible with `GROQ_FALLBACK_MODELS` but off by default, because they classify less reliably. Each classification and estimate records the model that produced it. Broken JSON from the model never stops a job: the batch is split and retried, and an item that fails twice is marked for review.

### Estimate effort

There is no fixed rate table. Section 5 estimates every requirement whose classification the consultant **approved** with a fit of Standard, Configuration, Partial fit, Custom development or Third-party. Needs review and Not software items are left out of the total and counted separately.

1. **Tasks (Groq).** For each requirement the model lists tasks by activity (`analysis_design`, `configuration`, `custom_development`, `integration`, `report`, `data_migration`, `testing`), each with low, likely and high hours, plus size drivers, assumptions and up to three questions for the client. It sees the requirement, the approved fit, apps, gaps, the consultant's note, and the RFP's project context and requested services (record kinds `project_context` and `service_requirement`).
2. **Checks in code.** Hours are sorted into low â¤ likely â¤ high and negative values are set to zero. Tasks must suit the fit: custom development in a Standard or Configuration item, a Custom item without custom development, a Partial fit with no task for its gaps, or a Third-party item without integration work is flagged. Any task over `ESTIMATE_MAX_TASK_HOURS` (160) is flagged for a scoping workshop. Malformed entries in the model's answer are skipped and flagged. A row the model reads as a business goal or benefit ("reduce licensing costs", "one source of truth") gets no tasks and a flag asking the consultant to reject it in the classification review; extraction and classification are also told that goals are context or Not software.
3. **Maths in code.** Expected hours per task use PERT: (low + 4 Ã likely + high) Ã· 6. The base setup of each app is estimated once per RFP, not per requirement. Apps are asked about in batches of `ESTIMATE_APP_BATCH` (8), each shown with its documentation section, and any app the model skips is asked again; apps still unanswered are listed in the UI and redone on the next run without redoing the others. Entries that are settings or features of another app (users, companies, a tool inside an app) can be marked *covered by* that app or the platform and get no hours. **Re-estimate base setup only** redoes the setup without touching the requirement estimates. Project management, user acceptance testing, training and go-live support are added as percentages of the build hours. The defaults are 15, 10, 8 and 7 percent (`ESTIMATE_ALLOWANCES`); each RFP can change them in the UI. The 80% range adds up the spreads instead of treating them as independent, because one estimator's errors tend to run the same way.
4. **Review.** Each estimate starts as pending review. The consultant can enter their own hours, approve or reject it, and add a note; their hours win. App setup hours can also be overridden. An estimate becomes out of date when the wording, the approved fit, the gaps or the apps change.
5. **Calibration.** Approved estimates are saved in `effort_history`, which records the first estimate and the approved hours. When a later RFP has a requirement that shares terms with one of them (PostgreSQL full text, same fit first), up to three are shown to the model as references, and it is told to scale towards the approved hours. In testing, a consultant's cut from 26h to 12h made a similar requirement on the next RFP come back at 13h instead of 26h. The history keeps the redacted requirement wording and survives deletion of the RFP (`rfp_id` is set to NULL); delete rows from `effort_history` to forget them.

6. **Questions for the client.** Each estimate brings up to three questions, which adds up to well over a hundred on a large RFP. After an estimate run, questions with the same wording are merged in code, and the rest go to Groq in small batches (`QUESTION_BATCH_TOKENS`, 2500) to be merged by topic, then, when there was more than one batch, one short call maps every batch's topics to one set of broad topics (at most 12) and the questions are merged again with each topic's questions side by side, so overlaps across batches merge too. Topics that differ only in spelling ("Users & Access", "Users and access") are one topic, and each topic's questions are listed together. Every merged question lists the requirements it came from, and a question the model leaves out is kept as it was. **Merge questions** redoes only this step. The proposal's clarifications section uses the merged list while it matches the current estimates, otherwise the full list.

The first RFPs are estimated without references, so review those estimates carefully: they set the scale for the later ones. Pricing is not calculated.

### Draft the proposal

Section 6 builds a Word draft, plus a separate commercial document when the RFP asks for prices separately or its structure has no pricing chapter. It needs at least one approved classification; anything not yet reviewed is listed as a review note next to the download (never in the document) rather than blocking it. The draft is also offered as a PDF.

- **Structure.** By default every draft follows the company's standard proposal (`api/defaults/proposal_blueprint.json`): company profile, executive summary, success stories, scope of work (challenges and outcomes, modules in scope), methodology, architecture, risks, governance, security, estimation and pricing, contact details, notes and support, as in the company's hand-made proposals (about 55 pages). The RFP's chapter requests are placed in it: each RFP chapter is answered by the company chapter holding its block (an "understanding" chapter by the executive summary, "solution" and "customisations" by the modules, "plan" or "prices" by estimation and pricing), and its brief is passed to that chapter's AI text. The requirement compliance matrix stays out of the document: it is an Excel download next to the proposal (and an annexure of the workshop report); when the RFP asks for one, a review note says to send it with the proposal. The questions still open for the client are the last annexure, "Open clarifications" (an RFP chapter asking for clarifications is answered by it): before the workshops the phase-1 questions; after them only the next round's questions (the included rows of the step 5 draft, or the questions sent for a round whose workshop is not processed yet); when nothing is left to ask the annexure and its contents entry are left out (unless an RFP chapter asked for clarifications: then it says "All clarifications are closed: every question is answered or covered by the assumptions stated in this proposal."), and a review note says the version can be treated as final; if high-impact questions of the draft are unticked, the note says so instead. If the next round's questions are not drafted yet it holds a highlighted placeholder, and a review note says to draft them first; another note says when the draft is out of date, or that the version can be treated as final once the client accepts its assumptions. RFP chapters no block covers (forms, declarations) are added after the company chapters; one that names the offer itself ("Offer document of the supplier") is this proposal and is left out with a note. The setting "The structure the RFP prescribes" uses the RFP's own chapters instead. Edit the blueprint's chapter titles, order, blocks and images to change every future proposal. Chapters start on a new page, after the cover and a Word table of contents. Each chapter's first level of sub-sections is numbered (2.1, 2.2 …; a chapter whose sections already say "Step 1" keeps its own), and the modules under Modules in scope get a third level (4.2.1 …). The table of contents lists the chapters, those sub-sections and the modules, chapters in bold (a blueprint chapter with `"toc_sections": false` lists only itself; the bundled blueprint lists sub-sections for the executive summary, scope of work, methodology, notes and support, as the reference proposal does), each with a dot leader and its page number. The page numbers come from laying the draft out with LibreOffice (headless, in the API image, with Carlito and Liberation fonts that have Calibri's and Arial's letter widths): the page of every heading is read from the PDF's bookmarks (`api/page_layout.py`), written into the entries, and the numbered draft is rendered again as the PDF download, so the PDF's contents are exact. Each entry links to a hidden bookmark on its heading through a PAGEREF field, as Word's own contents do: the entries are clickable, Word recounts the pages when it prints or saves as PDF, and after editing in Word, right-click the contents → Update Field → Update page numbers only. Word's own layout can differ from LibreOffice's by a line, so the numbers Word shows on screen before that update may be off by one page in a long draft. The field is not updated on open: a downloaded file opens in Protected View, and when editing is enabled Word would update it before laying out the pages and number every entry 1. Table column widths are written to the table grid as well as the cells, because LibreOffice (and other viewers) lay tables out by the grid. Without LibreOffice (a local run outside Docker) the entries have no page numbers, there is no PDF, and a review note says to update the field in Word.

- **Outline.** Sent to Groq are the RFP's `response_content_request` and `submission_instruction` records that weren't rejected. The model maps the RFP's mandated chapters to content blocks, keeping its numbers and titles. It also reads the submission rules: language, currency, separate pricing, page limits and deadline. Submission and packaging instructions (deadlines, "combine everything into one offer document") are kept as rules, not chapters. Code checks the outline. Each content block is used once; a later chapter that repeats it points back to the first. Every requested item must appear in some chapter or in the rules, or it gets its own section. The compliance matrix, assumptions and clarifications are added as appendices if the RFP's structure leaves them out, and so are filled-in library sections (support, data protection...) the RFP has no chapter for. Without any RFP instructions, a standard outline is used. A request with no words besides masked names gets no chapter, and an RFP chapter the writer finds asks for no content of its own (only "combine everything into one offer document") is left out with a review note.
- **Tables from reviewed data.** The compliance matrix (numbered rows: requirement, response, Odoo apps, remarks; internal ids and page references stay out of the client's document) (requirements with the same wording appear once, and a review note names them): Excel download `GET /api/rfps/{id}/compliance-matrix.xlsx`, built from the current reviewed rows. A partial or custom row's remark ends with "To build: …", the gaps reworded from what the Odoo documentation does not show ("No documented mapping to cost centres") to what is built ("Mapping to cost centres"). Customisations and integrations and the clarifications are tables for an RFP structure that asks for them. Estimation and pricing follows the company's layout: implementation line items covered (from the estimate's activities) with the timeline range (the plan scaled by the estimate's 80% range), team configuration (each activity mapped to project manager, functional consultant, developer or QA; each role is engaged for the weeks of the plan phases it works in, and the people needed are its person-weeks over those weeks), licence and hosting cost (users Ã licence price, hosting price from the settings), the overall cost summary (one-time implementation = person-days Ã day rate), payment terms, a milestone plan and the deliverables. Milestones split the build into module waves by business area, each given weeks in proportion to its modules' effort. The plan is sized from the estimate and the team size; data migration runs alongside the build. Missing prices are highlighted placeholders.
- **Modules in scope.** The apps of approved verdicts, leaving out platform features (users, companies, contacts, Studio: documentation categories essentials, general and studio) and apps the estimate marks as covered by another app's setup, in business-flow order and named as in the Odoo documentation. The settings can pick the modules instead. Each module gets a Feature | Description table and its process diagram from the company's feature library (`api/defaults/app_features.json`, images in `api/defaults/images/`; seeded once from a past proposal). A module without a diagram in the library gets one drawn from its features (the module in the centre, its key features around it). Feature rows with the same name appear once. A module the library lacks gets a feature table written by the LLM from the titles of its Odoo documentation pages and this RFP's requirements for it; a review note lists those so good ones can be added to the library.
- **Diagrams drawn per project.** The architecture chapter (or, in the RFP's structure, the solution chapter) gets a diagram drawn by code (`api/diagrams.py`) from this project's data: users, Odoo with the chosen edition and hosting, the modules in scope grouped by business area, a custom-modules box when there is custom work, the external systems it integrates with, and the database. The external systems are named by the LLM, in the same writing call, from the approved third-party and integration requirements; a review note lists them. The list is cleaned by code for every RFP, after the redacted names are restored: a line naming two systems ("SAP Marketing Cloud, SuccessFactors") becomes two, a name that repeats a more specific one ("SuccessFactors" beside "SAP SuccessFactors") is merged into it, and what the hosting platform itself provides (hosting, cloud infrastructure, encryption, backups, monitoring, environments) is left out, with a review note naming it. An integration diagram follows it (Odoo, each external system and the data exchanged, also named by the LLM in that call; both are scaled to share one page), and the milestone plan gets a timeline chart (Gantt-style bars over the weeks). Without integrations there is no external-systems column and no integration diagram; without modules in scope there is no architecture diagram. No image-generation model is used: every diagram is drawn by code with PyMuPDF from the project's data. Static images can still be added per chapter with `"image"` in the blueprint.
- **Company library.** Company name, profile, references, methodology, team, governance, support, data protection, payment terms, architecture, standard risks, deliverables, contact details and terms and conditions are inserted word for word. The architecture entry has one sub-section per hosting option; only the chosen one is kept. Standard risks come before the AI's project-specific risks; terms follow the AI's assumptions, with the estimate's hours for custom development, integrations and data migration. The company's own entries ship with the app in `api/defaults/company_library.json` and fill empty entries when the API starts; edits made in the UI are kept. They are never sent to the LLM. An empty entry becomes a highlighted placeholder and a review note; while the methodology is empty, the approach section is generic AI text.
- **AI-written sections.** The executive summary (purpose, key highlights, key outcomes, conclusion), current challenges with the outcome for each, project-specific risks, assumptions and exclusions, missing module feature tables and any RFP-specific chapter are written from a pack of redacted facts. Durations and effort in the facts are marked as ours, so the text never credits them to the RFP. That pack holds the client placeholder, the edition and hosting from the settings, project context, pain points, requested services, counts by answer type and module, apps, customisation gaps, effort and phases, each under a plain-language label so no internal field name reaches the text. The prompt states that we are the vendor and the people named in the RFP work for the client. Any figure in the text that isn't in the facts is flagged (requirement ids such as REQ-013 are not figures). Markdown headings, numbered lists, indented sub-bullets and tables in the text are converted to Word formatting. Numbered lists keep their own numbers. Non-breaking hyphens the model writes ("Real‑time") are printed as plain hyphens, so Word fonts without that glyph do not show "Real- time". Requirements still to be confirmed are in the facts as open points, so the text says they are confirmed in the analysis instead of solving them; they are neither promised as outcomes nor listed as assumptions or exclusions. If an AI section still names a system or portal that only an open point mentions (for example "Success Factors (SFS)" while that link is unapproved), a review note names the section and the requirement ids. The prompt allows only the apps, custom developments and integrations in the facts to be presented as delivered (other client problems are "to be confirmed in analysis") and keeps our configuration, localisation, migration, testing and training work from being assigned to the client. Rows without an approved fit show a neutral "to be confirmed" remark instead of the model's doubts. A user count is only used when its quote is found word for word in the RFP. Text is cached per section and rewritten only when its facts change. A section the model skipped, or whose marker it garbled, is asked for once more in its own call; a section still empty is flagged and never cached, so the next draft tries it again (an answer to that single-section call without a marker line, such as NONE for a chapter that only packages the others, is accepted as the section). An RFP chapter still left empty shows a placeholder naming the chapter, never the internal block description. Partly custom items count as custom work: the text may not describe the custom development as smaller than the list or exclude what it builds, and an exclusion that shares the key words of a custom item's "what is built" (for example a GDPR erasure mechanism) gets a review note. Remarks taken from the classifier's rationale keep their verbs singular after "the Odoo documentation" ("describes … but does not …"), and a consultant's note used as a remark ends with a full stop. A note on an approved row in the classification review always replaces the remark (also when the fit was kept), so a wrong rationale is corrected by writing a note; a changed fit without a note shows a placeholder. The Apps column of the classification review is editable (comma-separated app identifiers such as quality, maintenance, field_service); apps set on an approved row replace the classifier's in the matrix, the modules chapter, the facts and the estimate (the row's estimate becomes stale and is estimated again). On a partly custom or custom row with a consultant's note, the note is the whole remark (no "To build" gap text). The facts list the client problems met by standard Odoo or configuration with their apps, so covered problems are not written as "to be confirmed". With no custom report work the scope table shows "Standard Odoo reports" for reports and dashboards instead of "Not included". The Modules chapter setting starts from the apps of the approved rows; a list left unchanged is not saved, so the chapter keeps following the approved rows. A review note asks for the licence user count when a licence price is set but neither the settings nor the RFP give the number of users.
- **Word template.** Upload a branded .docx (styles, headers and footers are reused, the body is dropped) or a past proposal as PDF. From a PDF, code copies the page size, margins, header and footer items repeated on most pages (page numbers become a field), the cover images (logo) as a first-page header, and the body, heading and title fonts. The company template built this way from a past proposal ships in `api/defaults/proposal_template.docx` and is used when nothing is uploaded.
- **Settings.** Structure (company or RFP), client name, title (empty: the blueprint's), currency, day rate, team size, users, licence price per user per year, hosting cost per year, modules, Odoo edition, hosting, the client contact and who prepared the proposal (cover page). Review notes flag a currency that differs from the RFP's (or prices in the company library in another currency), restate the day rate per hour, and list Enterprise features when the edition is Community. Without a module list, every app tagged on an approved row becomes a module chapter and a milestone; a review note names the modules that come from a single requirement which also names other apps (often an incidental tag), so the list can be chosen here.
- **Names and contacts.** Redaction gives each organisation, person, e-mail address and phone number its own token ([ORG_1], [PERSON_2], [EMAIL_1], [PHONE_1]) and stores the originals with the extraction, in this database only. The draft restores all of them while the file is written. The proposal settings list them as client details (most mentioned first) for choosing the client name and the contact shown on the cover under the client's name. The client name is guessed from the most-mentioned organisation; confirm it in the settings. RFPs extracted before e-mails and phones were numbered keep only their names.

Drafts are saved in `data/proposals/<rfp id>/` (only the latest is kept), and the template in `data/templates/`. Both folders are git-ignored.

## Phase 2: workshop transcripts (requirement gathering)

The page has one tab per phase; the RFP is chosen (or uploaded) in the sidebar. After the deal is signed, the consultant works in **Phase 2 · Workshops after the deal is signed**, in six steps: 1 Add transcript, 2 Review answers, 3 Review requirement changes (with contradictions between workshops), 4 Update fit & estimate, 5 Next questions & proposal, and 6 Report & user stories (workshop summary, unanswered questions, user stories, exports). Each step starts with what it does, what to do and when it is done; the open step is kept when the page reloads. Nothing in phase 2 needs a trip back to phase 1: step 4 redoes the fit and estimate of what the workshops changed. Audio is not accepted; upload the meeting tool's transcript.

Phase 2 works in **workshop rounds**, as many as needed. Each round: process the transcripts (steps 1–4), then in step 5 draft the next round's questions and the next proposal version with what changed, and, if the client must still clarify something, confirm the questions for the next workshop. After each round the agent looks at every question the workshops reached (open points and answers) and every requirement a workshop added or changed, and drafts a question only where the unknown blocks the setup or changes scope or price; otherwise the agreed assumption stands. The rounds end when a draft has no question left to ask.

- **Formats.** TXT, WebVTT and SRT (Teams, Zoom, Meet exports), DOCX and PDF. Every layout becomes the same list of segments (`S-001`, speaker, time, text), which later steps cite. Recognised speaker layouts: Teams `<v Name>` cues, `Name: text` lines (with or without a `[00:12:30]` time before them), `Name 0:03` or `0:03 Name` header lines followed by the text, and standalone time lines. A label counts as a speaker when it repeats, or when labels start most lines; a one-off label such as "Decision:" stays in the text. Without speaker labels (meeting notes), each paragraph is one segment. Consecutive lines from one speaker are joined up to 1,500 characters; longer turns are split at sentence ends.
- **Redaction.** Speaker names are always masked as `[SPEAKER_n]`, and so are their capitalised name parts in the text ("Thanks Ravi"). In a role label such as "Busch IT Lead", the company word gets its own placeholder (the RFP's, when the RFP already masked it), so "Busch branding" is not read as the speaker. Role labels made of ordinary words ("Finance Head", "Speaker 2") stay readable. Contacts and other names are then masked with the same local redaction as the RFP. Placeholders share one numbering per RFP: a name already masked in the RFP or in an earlier approved transcript keeps its placeholder, so `[ORG_1]` means the same company everywhere. The consultant edits the preview (emptying a segment leaves it out) and approves it; only the approved redacted text is stored for the LLM steps, with the placeholder map kept locally.
- **Storage.** One row per transcript in `rfp_transcripts`; the same file added twice to one RFP is stored once. Originals are kept in `data/uploads/transcripts/`.

### Answers to the client questions

For an approved transcript, **Find answers to the client questions** runs a background job that matches the transcript against the questions phase 1 wrote for the client.

- **Frozen questions.** The first time a transcript is processed, the current client questions (the merged list while it matches the estimates, otherwise every question) are frozen in `rfp_documents.workshop_questions` with ids Q-001, Q-002... as round 1, the list sent to the client. Later rounds add their questions to the same list (Q-050... with their round), so answers always point at the questions actually asked. A transcript belongs to a round (chosen at upload, default the latest; it can be moved later) and is matched against the questions of its round and every earlier round, not later rounds'. A question sent for a round whose workshop is not processed yet shows as "Waiting for round N" and gets no suggested assumption.
- **Matching.** The approved segments are read in chunks of consecutive segments (`WORKSHOP_REQUEST_TOKENS`, default the classifier's 4,500-token request budget; a long question list is split too). For each question a chunk answers, the model returns a status (answered, partial, or deferred when the client will confirm later), a one- or two-sentence answer, what is still open, and up to three quotes with their segment ids.
- **Checks in code.** Every quote must appear word for word (ignoring case and punctuation, at least three words) in the cited segment or, when the model cited the wrong one, another segment of the chunk; an answer without such a quote is set aside. An "answered" whose own text says a part was not mentioned becomes partial; an answer whose first sentence only says the question was not addressed ("No valuation method was discussed in this part") is set aside, unless the sentence goes on to give an answer ("…, but they said …").
- **Second look.** The answers found go to the model once more, with only each question, the quoted client words and the segment they come from: "unrelated" sets the answer aside (a statement about mobile access offered for an SMS-gateway question), and "partly" turns a claimed full answer into a partial one.
- **Second search.** Each question still unanswered after the first pass is asked again with only the few segments that share its words (each with the segment after it, where the reply usually is), up to six questions per request; those answers get the same checks.
- **Combining.** Within a transcript, the answer shown is the most complete one; between equally complete ones, the one with more quoted client words (a closing recap of action items quotes little), then the later in the conversation. Across transcripts, the most complete one, then the later workshop. Every mention is kept with its speaker, time and transcript. Results are stored per transcript in `rfp_workshop_results`; when the approved text changes, that transcript's answers are shown as out of date until they are matched again. Names are restored only in the local UI.

### Review answers (step 2)

Every frozen question is offered with a suggestion: the answer found, plus an assumption for what is still open (partly answered, deferred) or for the whole question (not discussed). The consultant edits, approves or rejects each one; "Approve every shown row as it is" accepts the suggestions in bulk. A decision remembers the answer it was made against, and is flagged when a later transcript changes that answer.

- **Applying.** Saving attaches the approved answers to the comparison items of the requirements each question came from (`clarifications`). Answers about an app or the project as a whole go into the project context instead. The classification and estimate keys of exactly those items change, so step 4 (and phase 1) shows them as out of date and the next classification or estimate run redoes only them, with the client's answer and assumption in the prompt. Items without answers keep their keys. When the model named no open part, the suggested assumption reads "The remaining details will be confirmed in the analysis." (older wording such as "parts the quoted words do not cover" is replaced the same way in the proposal).
- **Must ask.** Step 5 looks at every point by itself; ticking "Must ask" forces a question for a point even when the agent would not ask. The approved assumption is used until the client answers; once a follow-up (or a follow-up of it, or a merged follow-up covering several points) gets an approved answer, the earlier assumption is dropped from the requirements and the proposal. "Asked in" shows the rounds a point was asked in; there is no limit on rounds.
- **Estimates write no questions.** Once the questions are frozen, estimates are told to return no questions (they widen the range and write an assumption instead), the merged list is no longer rebuilt, and phase 1 shows the frozen list. New questions come only from step 5.
- **Proposal.** The approved assumptions and confirmed facts feed the proposal's scope text and assumptions; the workshop report lists every question with its outcome. The "Open clarifications" annexure lists only what is still open for the next round. The proposal is drafted again after every round as a new version (step 5), whose "What changed" also counts the open clarifications.
- **Names.** The editor shows original names. On save, names already known from the RFP or the transcripts are replaced by their placeholders again, so the stored text (used in later prompts) stays redacted. A new name typed by the consultant is stored as written.

### Requirement changes and summary (steps 1, 3 and 6)

For an approved transcript, **Analyse requirements and summary** runs a second background job:

- **Reading.** Chunks of segments are read in order. The model returns statements of need (or "no longer needed") with quotes, and summary notes by topic: current process, desired process, decisions and key figures. Each chunk is told the topics seen so far so one topic keeps one name. A statement without a word-for-word quote is dropped.
- **Matching.** Each statement is compared with its five closest approved requirements (found locally by shared distinctive words) and classed as confirmed, changed, removed or new. The requirement id must be one of the candidates; a "changed" without a listed requirement becomes new, and "removed" needs a "no longer needed" statement.
- **Review.** Step 3 lists the findings with the RFP wording, the workshop wording and the quote. Accepting a finding changes phase 1 once: a changed requirement keeps its RFP wording and gets a `workshop_update` that search, classification, estimate and stories use from then on; a removed one is rejected; a new need is added as an approved requirement with the workshop as its source. The comparison items are rebuilt, so the affected items show as needing search, classification and estimate again (step 4). Applied findings cannot be undone here; edit the requirement in phase 1.
- **Summary.** Step 6 shows the notes per workshop by topic, with the segment they came from.

### Update fit & estimate (step 4)

Approved answers and accepted changes make the fit and estimate of exactly those requirements out of date. Step 4 brings them up to date in four parts, without going back to phase 1:

1. **Search and classify** the changed requirements: one background job (`workshop_refresh`) runs the phase-1 search and then the classification, each only for items whose wording or answers changed (their results show in phase 1 too).
2. **Review the new fit**: the new verdicts next to the fit approved before the workshops; approve them all or edit fit, decision and note.
3. **Estimate** the requirements whose approved fit has an out-of-date estimate (the phase-1 estimate job, so no new client questions).
4. **Review the new hours**: the new estimates next to the hours approved before the workshops.

A table lists every item the workshops touched (new, changed, client answer added) or that still waits for a step, with its next step and its fit and hours before and now. The fit and hours from before are kept on the item (`before_workshops`) the first time a workshop changes its wording or its classification or estimate is redone after the questions were frozen, so the comparison is always with the phase-1 decision. While the job runs, the phase-1 search, classification and estimate jobs and the review saves wait for it.

### Contradictions (step 3) and unanswered questions (step 6)

- **RFP versus workshops:** the changed and removed findings.
- **Between workshops:** subjects that two or more workshops discussed (the same question or the same requirement) go to the model, which flags the contradictory ones with a one-sentence summary. The check runs at the end of every answer or analysis job when what the workshops said changed, and can be run by hand. The consultant marks each one open or resolved with a note.
- **Gaps:** the questions nobody discussed and the assumptions that replace them.

### User stories and exports (step 6)

- **User stories.** One or two stories ("As a ..., I want ..., so that ...") with up to five testable acceptance criteria per agreed requirement, written from the workshop wording, the approved fit and apps and the approved answers. Non-software items and business goals are skipped. Stories are kept per item and rewritten only when the wording, fit, apps or answers change (about one request per six requirements).
- **Exports** (original names restored, using the proposal's Word template): the **workshop report** (workshops, summary, answers with outcomes, requirement changes with decisions, contradictions and assumptions, and as an annexure the requirement compliance matrix after the workshops, the base for the fit-gap analysis), **requirements and user stories** as DOCX, and the stories as CSV (UTF-8 with BOM for Excel).

### Next questions and proposal (step 5)

- **Rounds table.** Each round with its questions (phase 1, follow-up, new discovery, added by the consultant), when they were confirmed, its workshops and whether they were processed; each later round's questions download as DOCX for the client, grouped by topic, with what the client said earlier next to each follow-up.
- **Order.** Step 5 shows the next round's questions first and the proposal after them: draft the questions, then the proposal, so its annexure lists them. A warning says when the questions are not drafted yet or are out of date.
- **Proposal versions.** The proposal is drafted again after every round (the same job as phase 1, step 6; settings stay there): v1 before the workshops, v2 after round 1, and so on (the version is one more than the latest round with a processed transcript). Drafting again in the same round replaces that round's version; earlier versions keep their files and can still be downloaded. Each version saves a snapshot (modules, requirements with how each is delivered, hours, person-days, implementation price, licences, hosting, timeline, and the outcome of each client question). **What changed** compares the latest version with the one before: figures old → new, modules and requirements added, changed or removed, questions now confirmed and new assumptions; it shows on screen and downloads as DOCX. A draft made before versions existed has no snapshot, so the first comparison appears from the second saved version.
- **Next round's questions.** One background job (`next_questions`) looks at three things and writes at most one question per point: each **open point** (partly answered, deferred, not discussed, or an answer the consultant rejected), asking only the missing part and never what the client already said; each **answer**, for something new it names but does not explain ("we use BioTime" → does it have an export?), never asking the answered question again; and each **requirement a workshop added or changed**. For requirements the model sees the approved fit, the assumptions the classification and estimate already make, the client's approved answers and the questions already asked. Every question gets an impact: high (blocks the setup or can change scope or price by more than a few person-days) is ticked, medium is listed unticked as optional, low (a detail the analysis settles: counts of templates, categories, fields, layouts) is dropped and its assumption stands. A second request merges questions about the same subject into one (a question the answer leaves out stays as it is); a question that repeats one already asked is dropped, and a follow-up that reads like its earlier question is flagged for editing. Each point is looked at once for what the workshops said about it, and each requirement once per wording; a later workshop that changes the answer or the wording makes it eligible again. About one request per eight points, plus the merge.
- **Confirming or closing.** The consultant edits the wording, ticks or unticks rows or adds questions of their own, then confirms the draft as the next round's questions ("Confirm round N questions"; it sends nothing to anyone, the client gets the questions in the proposal's "Open clarifications" annexure): the included questions join the list with new ids, transcripts uploaded from then on belong to that round and are matched against them, and they are not drafted again. Unticked rows keep their assumptions and are not offered again. A draft with no question says everything is clarified or covered by agreed assumptions and that the latest proposal version can be treated as final; "Close: nothing to ask" (or "Close without asking" on a draft with questions) settles what it looked at without starting a round. A round can also start without questions, for a workshop that is planned anyway.

Phase 3 (fit-gap, FRD and BRD) is a separate later build.

## Tests

The tests run offline: a stub replaces the Groq client, and redaction uses the local spaCy model in the API image. From the project folder (PowerShell):

```powershell
docker compose run --rm --no-deps -e PYTHONPATH=/src -v "${PWD}:/src" -w /src --entrypoint sh api -c "pip install --user -q -r requirements-dev.txt && python -m pytest -q tests"
```
