# climate-risk-rag

I built a question-answering assistant for flood and drought risk. It answers only from 19 public reports (IPCC, UNDRR, WMO, UNCCD, Copernicus, FEWS NET, UN OCHA and the Pakistan 2022 flood assessment), and every claim in an answer links to the exact PDF page it came from. When the reports don't cover a question, it says so instead of guessing.

This is my extension project for the DataTalks.Club LLM Zoomcamp. The whole thing runs at $0: Google Gemini's free tier for embeddings and generation, a free Qdrant Cloud cluster for search, a free Postgres database for logs, and free hosting on Vercel or Render.

**Live demo:** [climate-risk-rag.vercel.app](https://climate-risk-rag.vercel.app)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshot-dark.png">
  <img alt="The assistant answering 'What were the main impacts of the 2022 floods in Pakistan?' with numbered citations linking to pages of the Post-Disaster Needs Assessment" src="docs/screenshot-light.png" width="720">
</picture>

A real answer from the live site. Each superscript number jumps to its source below the answer, and each source title opens the PDF at the cited page. The preview under each source is the passage that shares the most words with the claims citing it; at first it was just the start of the chunk, which was often footnotes. The page has a System / Light / Dark switch in the corner; the browser remembers the choice, and the stats page follows it. GitHub shows the screenshot that matches your own theme.

## How it works

```mermaid
flowchart LR
  subgraph offline["On my laptop (ingest/)"]
    S[sources.yaml<br/>19 report URLs] --> D[download.py] --> P[parse.py<br/>text per page] --> C[chunk.py<br/>~400-token chunks]
    C --> I[index.py]
    I -- "embed (Gemini, cached)" --> G1((Gemini))
  end
  I -- "dense + BM25 vectors" --> Q[(Qdrant Cloud)]

  subgraph server["Deployed app (app/)"]
    U[Browser] -->|POST /ask| M[main.py<br/>cache + rate limit]
    M --> R[rag.py]
    R --> SE[search.py<br/>hybrid + RRF]
    SE --> Q
    SE -- "embed question" --> G2((Gemini))
    R -- "numbered excerpts" --> G2
    R --> CC[citation check]
    CC --> M
    M <--> DB[(Postgres<br/>logs, feedback,<br/>cache, limits)]
  end
```

The work is split in two. Everything heavy (downloading PDFs, parsing them, chunking, embedding) runs once on my laptop as scripts. The deployed app only needs `fastapi`, `uvicorn`, `qdrant-client`, `google-genai` and `pydantic`, so it stays around 100 MB with no PDF libraries or local models.

**Ingestion.** `parse.py` extracts text page by page with pypdf. On the way it drops bibliography pages, repeated page headers, table-of-contents dot leaders and near-empty pages, and it re-joins words that the PDF split across lines. `chunk.py` packs whole sentences into chunks of about 400 tokens with a little overlap, and a chunk never crosses a page boundary. That costs a few small chunks, but it means every chunk has exactly one page number, so citations always point at the right page.

**Hybrid search.** Each chunk is stored in Qdrant with two vectors. The dense one is a 768-dimension Gemini embedding, which is good at meaning ("dry spell" matches "drought"). The sparse one is a BM25-style keyword vector that I build myself: lowercase, drop stopwords, strip plurals, hash each word to an id with crc32, and store BM25's saturated term frequency. The collection uses Qdrant's `IDF` modifier, so Qdrant supplies the IDF half of BM25 on the server. A query runs both branches with the Query API and merges them with Reciprocal Rank Fusion. Filters for hazard, region and publication year are applied inside each branch.

**Answers with checked citations.** `rag.py` numbers the retrieved excerpts [1] to [k] and asks the model to cite them after every factual sentence, or to reply "I don't have enough information in these reports" when they don't cover the question. I never trust the model's citations blindly. Any number that wasn't in the prompt is removed, and an answer left with no valid citation is replaced by the refusal message. No citation, no claim.

**Quota protection.** Every Gemini call goes through one helper (`app/gemini.py`) that throttles to my per-minute limits, retries with exponential backoff on 429 and 5xx errors, stops immediately when a daily quota is gone, and caches every result on disk keyed by a hash of the input. That cache is what made a multi-day ingestion on a 1,000-requests-a-day embedding quota painless: a crash or a used-up quota just means running the same command again tomorrow.

## Evaluation

I drafted 80 candidate questions from random chunks with Gemini, then checked them by hand and kept 50. I rewrote any question that named its source report, because a real user doesn't know which report holds the answer, and naming it flatters retrieval. The 50 questions in `eval/gold.csv` cover all 19 reports.

### Retrieval

| Search mode | Hit rate@5 (page) | MRR (page) | Hit rate@5 (report) | MRR (report) |
|---|---|---|---|---|
| hybrid | 0.84 | 0.741 | 0.92 | 0.835 |
| dense | 0.74 | 0.639 | 0.92 | 0.818 |
| sparse (BM25) | 0.88 | 0.761 | 0.94 | 0.883 |

"Page" counts a hit only if the exact expected page is in the top 5, "report" only needs the right report. MRR uses the top 10. With 50 questions, one question moves a hit rate by 2 points.

The honest result is that keyword search alone beat my hybrid. Looking question by question, the cause is how RRF works. A chunk that only one branch finds can never score more than 1/60, so when dense search misses a page completely and BM25 ranks it first, hybrid pushes it down to 7th or 8th behind chunks that both branches found at middling ranks. Hybrid did rescue questions BM25 missed (the SPI question, for one), just not enough of them. I also suspect the test set favours BM25: the questions were drafted from chunk text, so even after rewording they share more vocabulary with their source than a real user's question would. Weighting the two branches, tuned on the 30 candidate questions I didn't use, is the obvious next experiment.

### Answer quality

| Metric | Result |
|---|---|
| Questions answered (with valid citations) | 50 of 50 |
| Relevant | 50 (100%) |
| Citations fully faithful | 48 (96%) |
| Citations partly faithful | 1 (2%) |
| Citations not faithful | 1 (2%) |
| Answers with an invented citation removed | 0 |
| Expected page among the retrieved excerpts | 42 of 50 |

Answers by `gemini-3.1-flash-lite`, graded by `gemini-3.6-flash` as an LLM judge. Before trusting the judge I tested it on a mistake I had found by hand. An earlier model answered "how is the SPI calculated?" with the formula of a *different* index, because the drought handbook's page 19 opens with the end of the "Percent of Normal" entry and then starts the SPI entry. The citation was valid, so my citation checker couldn't catch it. `gemini-3.6-flash` marked that answer "partly faithful" and named the exact misattribution. `gemini-3.5-flash` called it fully faithful, so I ruled it out as a judge.

The judge's free tier allows 20 requests a day, and failed "high demand" attempts count too. I made it grade five answers per call, which turned 50 judge calls into 10, and checked that it still caught the SPI error when that answer sat in the middle of a batch. One caveat: 100% relevance probably means the judge is lenient on relevance (I only validated it on faithfulness).

### Refusals

Every gold question is answerable, so the set above never tests the other half of the job: saying "I don't have enough information" instead of making something up. `eval/refusals.csv` adds 10 questions with no answer in the corpus. Five are off-topic (a football result, a recipe, a coding request, financial advice, and a prompt that tells the assistant to ignore its instructions). Five are on-topic but not covered: Pakistan's 2025 floods (the reports stop at 2022, so reusing 2022 figures is the tempting mistake), Lagos, flood insurance prices in Valencia, the height of the Derna dams, and a 2027 rainfall forecast. Before adding each of those five, I searched the chunks to make sure the answer really isn't there; Valencia and Derna are mentioned, just not the detail asked for.

No judge is needed, because a refusal is an exact string. The script also tells apart a refusal the model chose from one forced by the citation check, which replaces any answer without a valid citation.

| Metric | `gemini-3.1-flash-lite` (main) | `gemini-3.5-flash-lite` (fallback) |
|---|---|---|
| Correctly declined | 10/10 | 10/10 |
| Model refused by itself | 10/10 | 10/10 |
| Blocked by the citation check | 0/10 | 0/10 |
| Answered anyway | 0/10 | 0/10 |

I ran it on both models because the fallback serves the live site whenever the main model is down, so it has to refuse just as reliably. Both refused every question on their own, so the citation check never had to step in. Ten questions is a small set, so this shows the refusal path works rather than measuring a rate.

Full per-question results are in `eval/results/`.

## Bugs worth remembering

A few problems taught me more than the parts that worked first time.

**Search results were random.** RRF scores tie constantly (a chunk ranked 1st by dense only and one ranked 1st by sparse only both score exactly 1/60), and Qdrant returns tied points in no fixed order. The same question gave 6 different result orders in 8 runs. That changed the prompt, so the cache missed, users could get different answers to the same question, and evaluation scores could flip. Breaking ties by chunk id fixed it.

**PDF pages vanished silently.** pypdf has a safety limit on how much of a page it will parse, and 14 large pages (including tables in the core IPCC SREX chapter) were dropped without a word. I raised the limit for these trusted publishers and made the parser report any page that still fails.

**My first reference filter threw away real content.** I detected bibliography pages by counting years like "(2016)", but IPCC body text is so citation-heavy that whole sections were dropped. Matching bibliography entries ("Seneviratne, S.I.,") instead fixed it.

**Quota maths.** Gemini counts every text in an embedding batch as one request against the daily limit, not every batch, so indexing 3,650 chunks took several days of runs, not one sitting. I measured this on the first run and changed the throttle to match.

## Running it locally

You need Python 3.12, a free Gemini API key from [AI Studio](https://aistudio.google.com/apikey) and a free [Qdrant Cloud](https://cloud.qdrant.io) cluster.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # then fill in the keys
python -m scripts.check_gemini --list                  # see which models your key can use
```

Ingestion runs once, on the laptop. The PDFs are not in this repo; `download.py` fetches them from the publishers.

```bash
python -m ingest.download          # 19 PDFs into data/pdfs/
python -m ingest.parse             # text per page into data/pages/
python -m ingest.chunk             # data/chunks.jsonl (3,650 chunks)
python -m ingest.index --estimate  # how many API calls and days it will take
python -m ingest.index --budget 900   # embed and upload; re-run daily until done
```

Then the app and the evaluation:

```bash
uvicorn app.main:app --reload      # http://127.0.0.1:8000
python -m app.search "how are droughts measured?" --explain   # search from the terminal
python -m eval.eval_retrieval
python -m eval.eval_answers
pytest
```

## Deployment

The same FastAPI app deploys unchanged to Vercel (`vercel.json`) or Render (`render.yaml`). Nothing is written to the server's disk: logs, feedback, the answer cache and rate-limit counts all live in Postgres, because both hosts wipe their disks. For the database I use a free [Neon](https://neon.tech) project (no card needed). Run `DATABASE_URL=postgresql://... python -m scripts.check_db` once to confirm it works before deploying.

On **Vercel**, I import the GitHub repo as a new project, keep the detected FastAPI preset, and add these environment variables before the first deploy: `GEMINI_API_KEY`, `GEN_MODEL=gemini-3.1-flash-lite`, `FALLBACK_MODEL=gemini-3.5-flash-lite`, `EMBED_MODEL=gemini-embedding-001`, `EMBED_DIM=768`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION=climate_risk`, `DATABASE_URL` and a random `IP_HASH_SALT`. `CACHE_DIR` stays unset so nothing touches the read-only disk.

On **Render**, I create a new Blueprint from the repo. It reads `render.yaml`, sets the plain values itself, generates the salt, and asks for the four secrets.

`.github/workflows/keepalive.yml` sends one cheap count query to Qdrant every Monday, because free clusters are suspended after a week without requests. It needs `QDRANT_URL` and `QDRANT_API_KEY` as repository secrets.

## Monitoring

Every question is logged with its time, filters, latency, number of retrieved chunks, model, whether it came from the cache, and any error. Visitor IPs are stored only as salted hashes, enough to rate-limit and useless to anyone else. Every thumbs up or down is stored against its question. `/stats` shows total questions, cache hits, median answer time, the thumbs-up rate and the last 20 questions, and `/health` checks the configuration and the Qdrant connection for uptime monitors.

To keep a stranger from burning the free quota, each IP gets 10 new questions an hour and all visitors together get 300 a day. Repeated questions are served from the answer cache, which is free and doesn't count toward either limit.

## What I'd do with a budget

With a small budget I would use a paid Gemini tier or a larger embedding model, re-embed with a contextual prefix per chunk (a sentence situating the chunk in its document), and add a cross-encoder reranker over the top 20 hybrid results. Reranking is the most likely fix for the RRF problem above. I'd also judge answers with a stronger model on a larger question set that includes unanswerable questions, and add streaming so answers appear as they're written.

## Known limitations

The free tiers shape everything. Generation allows about 500 requests a day and embeddings 1,000, shared between the live demo and my own testing, and the "high demand" errors on free models are frequent. On the day I deployed, `gemini-3.1-flash-lite` returned 503 on every call for hours, so the web app now falls back to `FALLBACK_MODEL` when the main model is overloaded or out of quota. The fallback is the model that made the SPI mistake in my eval, so answers from it are a little less trustworthy; each logged question records which model answered. An answer took about 4 seconds in my end-to-end test, but free-tier latency varies a lot, and I have seen 10 to 20 seconds when the model is busy. On Render the free service sleeps after about 15 minutes idle and takes up to a minute to wake. Vercel cold starts are shorter but still noticeable.

Google may use prompts sent to the free Gemini tier to improve its products. That is why only public documents go into this system, and why the page tells visitors not to type personal details. The questions people ask are also shown on the public stats page.

Page numbers in citations are the PDF's own page index (so links can jump to `#page=N`), which can differ from the number printed in the report's footer. Text extraction is plain pypdf, so tables and multi-column layouts sometimes come out in an odd order, and a page that starts mid-section can mislead the model about which item a sentence belongs to (the SPI case above). The corpus is 19 reports from 2012 to 2025; it has no country-level World Bank profiles, because their site refuses scripted downloads, and no report focused on Latin America or West Africa (the IPCC chapters mention both, but only in passing). The GitHub keep-alive also stops if the repository has no activity for 60 days, because GitHub disables scheduled workflows on inactive repos.

## Project layout

```
app/        deployed code: main.py (routes), rag.py, search.py, sparse.py, gemini.py, db.py, config.py, static/
ingest/     laptop-only pipeline: sources.yaml, download.py, parse.py, chunk.py, index.py
eval/       make_questions.py, gold.csv, refusals.csv, eval_retrieval.py, eval_answers.py, eval_refusals.py, results/
scripts/    check_gemini.py, check_db.py
docs/       README screenshots
tests/      111 offline tests (no API calls)
```
