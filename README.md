# rag-experiments

I'd implemented conventional vector search before and experimented with query rewriting, HyDE and corrective retrieval. When I started working with vectorless RAG, it didn't make much sense to me to just use it in another RAG application without getting into the nitty-gritty of how these approaches differ.

So I picked a paper, put together a set of questions and ran them through three different RAG pipelines: baseline vector retrieval, corrective retrieval and tree-based vectorless retrieval. I wanted to see where each one does well, where it fails, and what it takes to get a better answer.

The numbers here will vary with the document, chunking strategy, models, questions, amount of context retrieved and several other factors. They're meant to give a sense of the trade-offs, not establish which approach is universally better.

## Results

I used [Attention Is All You Need](docs/attention.pdf) ([paper on arXiv](https://arxiv.org/abs/1706.03762)), a 15-page PDF, and ran the same 15 questions through each pipeline. All 45 runs completed successfully.

### Query-time results

| | Baseline | Corrective | Vectorless |
| :--- | ---: | ---: | ---: |
| Relevant page matches | 8/12 (67%) | 10/12 (83%) | **12/12 (100%)** |
| Answer correctness (out of 2) | 1.73 | 2.00 | 2.00 |
| Faithfulness (out of 2) | 1.80 | 1.93 | 2.00 |
| Average retrieval time | **0.28s** | 4.68s | 3.18s |
| Average total latency | **1.54s** | 5.98s | 4.46s |
| Average retrieval LLM tokens | 0 | 2,917 | 3,159 |
| Average generation LLM tokens | 1,432 | 1,562 | 3,042 |
| Average total LLM tokens | **1,432** | 4,479 | 6,201 |
| Average embedding tokens | 19 | 200 | 0 |
| Correct abstentions | 3/3 | 3/3 | 3/3 |
| Incorrect abstentions | 2/12 | 0/12 | 0/12 |

Latency and token usage are averages per question across all 15 questions. The relevance metric counts only the 12 answerable questions. The correctness and faithfulness scores come from an LLM judge, not human annotation.

The more interesting difference was in paraphrased questions. All three pipelines scored 2/2 on direct questions, but baseline dropped to 1/2 on paraphrased ones. Corrective and vectorless both scored 2/2 there.

Vectorless was around 26% faster than corrective in this run, despite using around 38% more LLM tokens. Corrective retrieval can go through multiple rounds of model calls and searches before it gets to generation. Vectorless sends the tree to the model and then retrieves the selected pages, which can mean fewer sequential calls but more text to process.

### What about indexing?

The query-time figures don't tell the whole story. Baseline and corrective retrieval share a vector index, while vectorless needs a document tree before it can retrieve anything.

| One-time indexing work | Shared vector index | Vectorless index |
| :--- | ---: | ---: |
| PDF pages | 15 | 15 |
| Embedding requests | 1 | 0 |
| Embedding tokens | 11,525 | 0 |
| Generative LLM requests | 0 | 14 |
| LLM input tokens | 0 | 17,089 |
| LLM output tokens | 0 | 2,835 |
| **Total tokens processed** | **11,525** | **19,924** |

The vector pipeline uses `text-embedding-3-small`. The measured PageIndex build uses `gpt-6-luna` for indexing and summarization.

While writing this up, I realised I hadn't recorded the LLM usage when building the original PageIndex tree. I ran a fresh indexing job in an isolated temporary directory using the same indexing configuration, leaving the index used for the benchmark untouched. It took 19.2 seconds, made 14 successful API requests with no cached input tokens, and the measured token totals matched the SDK's own usage totals.

The vector token count comes from the earlier indexing run. I didn't record its build time, so there's no direct indexing latency comparison here.

Embedding and LLM input/output tokens are priced differently, so the combined token counts aren't a direct monetary cost comparison. The tables exclude the separate LLM judging stage.

**Data and results:** [Dataset](eval/dataset.json) · [Benchmark summary](eval/benchmark-results.md) · [Raw runs](eval/results/run-2026-12-23T13-07-23-584Z.jsonl) · [Judge scores](eval/results/run-2026-12-23T13-07-23-584Z.scores.jsonl) · [PageIndex indexing measurement](eval/results/pageindex-indexing-2026-12-26T05-32-25-285Z.json)

## How the pipelines work

### Indexing

Both paths start with the same PDF but organise its contents differently.

```mermaid
flowchart TD
    PDF["PDF"]
    subgraph V["Vector indexing"]
        direction TB
        P["Producer"] --> Q["BullMQ / Redis"]
        Q --> W["Worker"]
        W --> C["Extract pages and split into chunks"]
        C --> E["Generate embeddings"]
        E --> DB[("Qdrant: vectors + text")]
    end
    subgraph T["Vectorless indexing"]
        direction TB
        PI["PageIndex"]
        PI --> TREE[("Section tree: titles, page ranges, summaries")]
        PI --> PAGE[("Original page text")]
    end
    PDF --> P
    PDF --> PI
```

**Vector indexing.** I used BullMQ and Redis to move document processing out of the producer. A worker extracts text with LangChain's PDFLoader, splits each page into chunks of up to 1,000 characters with 200-character overlap, generates embeddings in batches and stores them in Qdrant. This produced 52 chunks.

Chunk IDs are deterministic UUIDv5 values derived from the document ID and chunk index. If a job runs twice, Qdrant overwrites the corresponding points instead of creating duplicates. Jobs retry up to three attempts with exponential backoff. There's still an edge case: if a document is re-indexed with fewer chunks, old trailing points can remain.

[Producer](src/producer.ts) · [Worker](src/worker.ts) · [Chunk IDs](src/vector/chunk-id.ts) · [Qdrant](src/vector/qdrant.ts)

**Vectorless indexing.** Rather than splitting a document into independent chunks for similarity search, [PageIndex](https://github.com/VectifyAI/PageIndex) gives me a tree representing its sections and their relationships. Each node has a title, a page range and, where available, a summary. The original page text is stored separately.

For example, the paper's Model Architecture section contains more specific subsections, including Positional Encoding. A retriever can use that structure to decide which pages to read.

See the [actual tree](examples/attention-tree.json) generated for this experiment.

I used PageIndex's local Python SDK. Rather than setting up a separate Python service, I wrote a small TypeScript adapter that launches a Python subprocess and parses its JSON output. The rest of the pipeline stays in TypeScript.

[PageIndex indexing](src/vectorless/pageindex_index.py) · [Python reader](src/vectorless/pageindex_read.py) · [TypeScript adapter](src/vectorless/pageindex.ts) · [Index usage measurement](eval/measure_pageindex_indexing.py)

### Retrieval

```mermaid
flowchart TD
    Q["Question"]
    subgraph B["Baseline"]
        direction TB
        B1["Embed question"] --> B2["Find top 5 chunks"]
    end
    subgraph C["Corrective"]
        direction TB
        C1["Query translation + HyDE"] --> C2["Embed and search"]
        C2 --> C3["Fuse rankings (RRF)"]
        C3 --> C4{"Enough context?"}
        C4 -->|"No, can retry"| C5["Refine query and add new chunks"]
        C5 --> C4
    end
    subgraph L["Vectorless"]
        direction TB
        L1["Read document tree"] --> L2["LLM selects relevant nodes"]
        L2 --> L3["Resolve unique pages"]
        L3 --> L4["Read original page text"]
    end
    Q --> B1
    Q --> C1
    Q --> L1
    B2 --> G["Shared answer generation"]
    C4 -->|"Yes or correction stops"| G
    L4 --> G
    G --> A["Answer + sources"]
```

**Baseline.** The original question is embedded using the same model as indexing. Qdrant returns the five closest chunks by cosine similarity. Those chunks go to the generator.

[Code](src/vector/retrieve.ts)

**Corrective.** The original question goes through query translation and HyDE concurrently. Translation produces a rewrite, a broader step-back question and up to four sub-questions. HyDE creates a hypothetical answer-like passage to use for searching, not as evidence for the final answer.

After removing duplicate search inputs, I embed them in a batch, search Qdrant concurrently and merge the rankings with reciprocal rank fusion (RRF). RRF combines results by their positions in the ranked lists rather than trying to compare cosine scores from different queries.

The top five fused chunks go through an LLM context evaluation. If they're insufficient, the evaluator suggests a refined query and the pipeline searches again, keeping the earlier context and adding new chunks. Corrections are capped at two, with early exits for repeated queries or no new chunks. If the context is still insufficient after that, the generator can decline to answer.

[Query translation](src/advanced/query-translation.ts) · [HyDE](src/advanced/hyde.ts) · [RRF](src/advanced/rrf.ts) · [Advanced retrieval](src/advanced/advanced-retrieve.ts) · [Corrective retrieval](src/advanced/corrective-retrieve.ts)

**Vectorless.** I format the indexed tree as an indented table of contents and send it to the model along with the question. The model selects node IDs, which I validate against the tree. I then expand those nodes into page ranges, remove overlapping pages and fetch their original text.

This implementation uses PageIndex to build and store the tree, with my own node-selection and retrieval logic. It sends the whole table of contents to the selection model rather than implementing a multi-step tree search. No embeddings or vector database are involved in this path.

[Node selection](src/vectorless/select-nodes.ts) · [Vectorless retrieval](src/vectorless/vectorless-retrieve.ts)

All three pipelines use the same [answer generator](src/generation/generate-answer.ts), which receives the retrieved text, answers using that context and cites the passages it used. It doesn't need to know which retrieval strategy was used. The common entry point is [`runRag` in src/rag.ts](src/rag.ts).

## How I evaluated it

Getting the right page and producing the right answer are two different things, so I measured them separately.

The [dataset](eval/dataset.json) has five direct questions, four paraphrased questions, three that draw on multiple sections and three deliberately unanswerable questions. Each contains a reference answer and a list of relevant pages where applicable.

```mermaid
flowchart LR
    D["15 questions × 3 modes"] --> R[("45 saved runs")]
    R --> P["Page matching"]
    R --> C["Correctness judge"]
    R --> F["Faithfulness judge"]
    C --> S[("45 saved scores")]
    F --> S
    P --> M["Benchmark report"]
    S --> M
    R --> M
```

- **Page match:** compare the retrieved page numbers against the labelled pages. Some questions require all their labelled pages; others only need one.
- **Correctness (0–2):** compare the generated answer to the reference answer. The judge sees the question and whether it is answerable, but not the retrieved passages.
- **Faithfulness (0–2):** check whether the answer is supported by its retrieved context. This judge doesn't see the reference answer.
- **Abstention:** whether the answer declines to provide information. This is desirable for an unanswerable question but not for an answerable one.

Neither judge is explicitly told which retrieval mode produced the answer. Both use the same model family as the generator (`gpt-5.4-mini` in the benchmark). Judging and aggregation work on saved JSONL records, so neither requires running retrieval again.

[Runner](eval/run.ts) · [Judge](eval/judge.ts) · [Aggregation](eval/summarize.ts)

### What the scores miss

A page match isn't proof that a vector chunk contains the necessary information, and a missed page doesn't necessarily mean the answer is wrong. Corrective scored full correctness despite missing two labelled page matches. Page matching also doesn't penalise irrelevant pages; retrieving half the paper can score just as well as retrieving only the relevant page.

I also found a weakness in the judge. On `multi-section-01`, baseline and corrective omitted the base model's training duration but still received 2/2. So I wouldn't read a perfect average correctness score as a guarantee that every answer is complete.

Vectorless can select a broad parent section, which means all its pages may end up in the final context. That helps coverage but increases token consumption. This implementation has no explicit page budget.

## Running the experiment

You'll need Bun, Python, Docker Compose and an OpenAI API key. I used Bun 1.4.0 and Python 3.12. Run the commands from the repository root.

```bash
bun install --frozen-lockfile
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
docker compose up -d --wait
```

On Windows with Git Bash, replace `.venv/bin/python` with `.venv/Scripts/python.exe`. Set `OPENAI_API_KEY` in `.env`. Model and other settings are documented in [`.env.example`](.env.example).

The [PDF](docs/attention.pdf) is already in the repository.

**1. Index the document**

Start the worker:

```bash
bun src/worker.ts
```

In another terminal:

```bash
bun src/producer.ts doc-1 docs/attention.pdf
```

Wait for indexing to finish, then generate the PageIndex tree:

```bash
.venv/bin/python src/vectorless/pageindex_index.py
```

This prints a PageIndex document ID. Keep it for the vectorless queries.

**2. Try the three pipelines**

```bash
PI_DOC="pi-your-document-id"

bun src/query.ts --mode baseline "Why are the dot products scaled?"
bun src/query.ts --mode corrective "Why are the dot products scaled?"
bun src/query.ts --mode vectorless --doc "$PI_DOC" "Why are the dot products scaled?"
```

**3. Run the benchmark**

```bash
bun eval/run.ts --vector-doc doc-1 --pageindex-doc "$PI_DOC" --limit 1
```

Remove `--limit 1` to run all 45 combinations. Use the results path printed by the runner:

```bash
RUN="eval/results/run-your-timestamp.jsonl"

bun eval/judge.ts "$RUN"
bun eval/summarize.ts "$RUN"
```

To regenerate the published report directly from the saved results (no API calls):

```bash
bun eval/summarize.ts eval/results/run-2026-12-23T13-07-23-584Z.jsonl
```

To measure a fresh PageIndex build without touching your existing index:

```bash
.venv/bin/python eval/measure_pageindex_indexing.py
```

This makes paid API calls and saves a measurement JSON file under `eval/results/`. Run the TypeScript test suite with `bun test`.

## Closing thoughts

An experiment on a 15-page research paper doesn't tell me how these pipelines would behave on a customer support knowledge base with information spread across hundreds of articles, or on a long contract where several clauses need to be read together.

For an actual application, I'd run a more detailed version of this experiment with the documents and questions relevant to that use case. I'd compare the approaches with similar context budgets, manually review the judge's scores, and measure actual API costs and latency over repeated runs, including concurrent requests. The timings here include network delays and, for vectorless retrieval, Python subprocess startup.

For this particular paper, though, the document structure was useful. If I'm asking about positional encoding, there's a section dedicated to it that the tree-based retriever can select. At the same time, the baseline had no trouble with direct questions like how many attention heads the model uses.

I can already see how many tokens query translation, HyDE, embeddings and context evaluation consume individually. If I wanted to know whether HyDE alone justifies its extra overhead, though, I'd need to compare the quality of answers with and without it.

I could've read somebody else's benchmark and moved on, but I wanted to implement the three pipelines myself and get a feel for the differences. I'm probably going to be a little less keen to throw every RAG pattern I know at the next PDF without first checking whether the simple version is even struggling.

[MIT License](LICENSE)
