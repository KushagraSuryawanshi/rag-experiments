# rag-experiments

While implementing vectorless RAG, I wanted to see how much difference the way we retrieve information actually makes. A good generation prompt isn't much use if the LLM never receives the information it needs.

I'd already implemented conventional vector search and experimented with query rewriting, HyDE and corrective retrieval. Instead of building another chat application, I wanted to compare the three approaches on the same document, using the same questions and generation model. How often do they find the right information, and how much extra time and tokens does that take?

## What I found

I ran 15 questions against [Attention Is All You Need](https://arxiv.org/abs/1706.03762), once per strategy. All 45 executions completed successfully.

| | Baseline | Corrective | Vectorless |
| :--- | ---: | ---: | ---: |
| Relevant page matches | 8/12 (67%) | 10/12 (83%) | **12/12 (100%)** |
| Answer correctness (out of 2) | 1.73 | **2.00** | **2.00** |
| Faithfulness (out of 2) | 1.80 | 1.93 | **2.00** |
| Average latency | **1.54s** | 5.98s | 4.46s |
| Average LLM tokens | **1,432** | 4,479 | 6,201 |
| Average embedding tokens | 19 | 200 | **0** |
| Incorrect refusals | 2/12 | 0/12 | 0/12 |

All three correctly declined to answer the three unanswerable questions.

**These are query-time results only.** The token counts include retrieval-side LLM calls, such as vectorless node selection, and answer generation. They do not include building the indexes (initial chunk embeddings or PageIndex tree construction and summarization) or the separate judging step. I did not record PageIndex's indexing usage, so I can't calculate or compare its full indexing cost from this run.

What stood out wasn't the overall correctness score so much as where the difference came from. All three strategies scored 2/2 on the direct questions. The baseline dropped to an average of 1/2 on paraphrased questions, whereas the other two scored 2/2. For a simple question that closely matches the language of the document, the extra retrieval steps may not buy much.

Vectorless retrieval was about 26% faster than corrective retrieval in this run, but used roughly 38% more LLM tokens. Fewer sequential model calls can reduce latency even when the amount of text processed is greater.

These are results from a small experiment, not a general ranking of RAG architectures. The judge's scores also need some scrutiny; more on that below.

**Experiment artifacts:** [Dataset](eval/dataset.json) · [Full benchmark summary](eval/benchmark-results.md) · [Raw runs](eval/results/run-2026-12-23T13-07-23-584Z.jsonl) · [Judgements](eval/results/run-2026-12-23T13-07-23-584Z.scores.jsonl)

## How I built it

There are two separate phases: indexing, which prepares a document once, and retrieval, which happens each time a question comes in.

### Indexing

```mermaid
flowchart LR
    PDF["PDF"] --> P["Producer"]
    P --> Q["BullMQ / Redis"]
    Q --> W["Worker"]
    W --> L["Load PDF pages"]
    L --> C["Split into chunks"]
    C --> E["Batch embeddings"]
    E --> V[("Qdrant")]
    PDF --> PI["PageIndex (Python)"]
    PI --> T[("Local tree and page text")]
```

For the vector path, I used BullMQ and Redis so the producer can submit an indexing job without waiting for the document to be processed. The worker loads the PDF, splits it into chunks of up to 1,000 characters with 200 characters of overlap, embeds them in batches and upserts them into Qdrant. The paper produced 52 chunks.

I wanted reprocessing a job to be safe, so point IDs are deterministic UUIDv5 values derived from the document ID and chunk index. Repeated writes overwrite the corresponding points rather than inserting duplicates. Jobs use exponential backoff with up to three attempts, and the worker drains active work during graceful shutdown. There is still a limitation: re-indexing a document with fewer chunks can leave stale points behind.

For the vectorless path, [PageIndex](https://github.com/VectifyAI/PageIndex) builds a tree of section titles, page ranges and summaries. The original page text is stored separately. Here's the [tree generated for the paper](examples/attention-tree.json). I used the local Python SDK with a thin TypeScript adapter, so I could reuse the rest of the application without adding a separate Python web service. Bun invokes a Python subprocess and reads JSON from stdout.

Indexing code: [Producer](src/producer.ts) · [Worker](src/worker.ts) · [Vector storage](src/vector/qdrant.ts) · [PageIndex indexing](src/vectorless/pageindex_index.py) · [Python adapter](src/vectorless/pageindex.ts)

### Three ways to retrieve context

The answer-generation step is shared across all modes. Each retriever hands it passages of text and source metadata; it doesn't know how those passages were found.

```mermaid
flowchart TB
    Q["User question"]
    subgraph B["Baseline"]
        direction TB
        B1["Embed original question"] --> B2["Qdrant: top 5 chunks"]
    end
    subgraph C["Corrective"]
        direction TB
        C1["Query translation + HyDE"] --> C2["Batch embed and search"]
        C2 --> C3["Reciprocal rank fusion"]
        C3 --> C4{"Context sufficient?"}
        C4 -->|"No, retry budget remains"| C5["Refine query, search and append"]
        C5 --> C4
    end
    subgraph L["Vectorless"]
        direction TB
        L1["Question + document tree"] --> L2["LLM selects node IDs"]
        L2 --> L3["Resolve nodes and deduplicate page ranges"]
        L3 --> L4["Read original page text"]
    end
    Q --> B1
    Q --> C1
    Q --> L1
    B2 --> G["Shared answer generation"]
    C4 -->|"Yes or done correcting"| G
    L4 --> G
    G --> A["Grounded answer + sources"]
```

**Baseline.** Embed the question with `text-embedding-3-small` (1,536 dimensions) and take the five nearest chunks from Qdrant using cosine similarity. [Implementation](src/vector/retrieve.ts)

**Corrective.** Query translation produces a clearer rewrite, a broader step-back question and up to four sub-questions. HyDE generates a hypothetical answer passage; it's used to search, never as evidence for generation. The two prompts run concurrently. After deduplication the search inputs are embedded in a batch, searched concurrently and merged with reciprocal rank fusion (RRF, k = 60).

The top five fused chunks go through a context-sufficiency check. If the evidence is incomplete, the model suggests a better search query. Up to two corrections add unique chunks to the existing context. The loop stops early on a repeated query or no new chunks; generation still runs if the final verdict is insufficient, and can decline to answer. [Implementation](src/advanced/)

**Vectorless.** The model sees an indented table of contents derived from the indexed tree, not an embedding of the question. It returns relevant node IDs. I validate the IDs, expand and deduplicate the selected page ranges, and retrieve the original text of those pages. There is no vector store involved in this retrieval path. This is a deliberately simple tree-selection approach using PageIndex, not a reproduction of its full agentic search. [Implementation](src/vectorless/)

All three are exposed through [`src/rag.ts`](src/rag.ts), which handles retrieval, shared generation and usage/latency reporting.

## Evaluating the answers

I wanted to measure two things separately: whether we found the right information and whether we answered the question correctly.

The [dataset](eval/dataset.json) contains five direct, four paraphrased, three multi-section and three unanswerable questions. Each has a reference answer and, where applicable, labelled PDF pages. Some questions need every labelled page; for others, any one of the pages is sufficient.

```mermaid
flowchart LR
    D["15 questions"] --> R["Run all 3 modes"]
    R --> J[("45 run records")]
    J --> P["Correctness judge"]
    J --> F["Faithfulness judge"]
    P --> S[("45 score records")]
    F --> S
    J --> A["Aggregate by mode"]
    S --> A
    A --> M["Markdown benchmark report"]
```

The two judges see different things:

- **Correctness (0–2):** question, answerability, reference answer and generated answer. No retrieved passages.
- **Faithfulness (0–2):** generated answer and the retrieved passages. No reference answer.
- **Page match:** an ordinary programmatic comparison of retrieved page numbers against the dataset. No LLM involved.
- **Abstention:** whether the answer declines to answer; appropriate for unanswerable questions, a failure for answerable ones.

Neither judge is told which retrieval strategy produced the answer. The judges use the same model family as the generator (`gpt-5.4-mini` in the published run). The evaluation is separate from retrieval: I can rejudge or summarize the saved responses without running the RAG pipelines again.

Code: [Run](eval/run.ts) · [Judge](eval/judge.ts) · [Summarize](eval/summarize.ts)

### A few things the averages don't tell you

- In the two baseline failures, the pipeline didn't find the expected page and declined to answer. Both advanced pipelines received full correctness marks. The corrective configuration combines several retrieval techniques, so this experiment doesn't isolate which individual technique was responsible.
- Corrective retrieval got full correctness on all 15 questions despite missing two labelled page matches. Other passages can contain enough information, and a page-level match is not proof that a vector chunk contains the necessary evidence.
- There is a concrete weakness in the judge: on `multi-section-01`, baseline and corrective omitted the base model's training duration but still received 2/2. A perfect average correctness score here means the judge awarded full marks, not that every answer was independently verified as complete.
- Vectorless retrieval can return broad sections and send entire pages to the generator. This helps coverage, but the additional context is reflected in generation token usage. The current implementation doesn't impose a maximum page budget.

The [complete report](eval/benchmark-results.md) includes question-category scores, retrieval and generation latency separately, and token counts for each stage.

## Run it yourself

Requirements: Bun, Python 3.10+, Docker Compose and an OpenAI API key. I used Bun 1.4.0 and Python 3.12. Indexing and the API-backed parts of evaluation incur usage charges.

All commands are run from the repository root.

```bash
bun install --frozen-lockfile
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
docker compose up -d --wait
```

On Windows with Git Bash, use `.venv/Scripts/python.exe` in place of `.venv/bin/python`. Set `OPENAI_API_KEY` in `.env`; the available settings are in [`.env.example`](.env.example).

The test paper is already included as [`docs/attention.pdf`](docs/attention.pdf). No separate download is needed.

**1. Index the document.** Start the vector indexing worker in one terminal:

```bash
bun src/worker.ts
```

In another terminal:

```bash
bun src/producer.ts doc-1 docs/attention.pdf
```

Wait for the worker to finish. Then build the PageIndex tree:

```bash
.venv/bin/python src/vectorless/pageindex_index.py
```

Use the document ID printed by PageIndex in the commands below. The local `.pageindex/` store is generated on your own machine.

**2. Ask a question.**

```bash
PI_DOC="pi-your-document-id"  # replace with the printed ID

bun src/query.ts "Why are the dot products scaled?"
bun src/query.ts --mode corrective "Why are the dot products scaled?"
bun src/query.ts --mode vectorless --doc "$PI_DOC" "Why are the dot products scaled?"
```

**3. Benchmark.**

```bash
bun eval/run.ts --vector-doc doc-1 --pageindex-doc "$PI_DOC" --limit 1
```

Remove `--limit 1` to run all 45 combinations. Set `RUN` to the newly printed results path.

```bash
RUN="eval/results/run-your-timestamp.jsonl"

bun eval/judge.ts "$RUN"
bun eval/summarize.ts "$RUN"
```

Judging makes two requests per successful run and replaces the corresponding scores file. Summarizing only reads the two saved files; it makes no API requests. To reproduce the published summary without rerunning the experiment:

```bash
bun eval/summarize.ts eval/results/run-2026-12-23T13-07-23-584Z.jsonl
```

Run the tests with `bun test`.

## What I would change in a larger experiment

This experiment uses one short, widely known paper and one execution per question. A larger benchmark would need less familiar documents, more questions, repeated runs, a calibrated human-reviewed judge, and comparable context budgets across strategies. The current page-match metric also doesn't penalize irrelevant pages. The fact that vectorless returned every labelled page shouldn't be confused with retrieving only the relevant information.

The reported timings include network latency and Python subprocess startup, and the strategies ran sequentially in a fixed order. I haven't compared the one-time cost of building the two indexes, actual dollar cost, performance under concurrent requests, or hybrid search.

My takeaway from building this is that retrieval strategy should be chosen based on the questions the system actually receives. More sophisticated retrieval helped in this small benchmark when queries were phrased differently from the source. It also introduced costs that simply weren't justified for every question.

[MIT License](LICENSE)
