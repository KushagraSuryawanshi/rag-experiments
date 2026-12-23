import { parseArgs } from "node:util";

import { correctiveRetrieve } from "./advanced/corrective-retrieve";
import {
  generateAnswer,
  type ContextChunk,
  type GenerationUsage,
} from "./generation/generate-answer";
import type { EmbeddingUsage } from "./vector/embed";
import { retrieve } from "./vector/retrieve";
import { vectorlessRetrieve } from "./vectorless/vectorless-retrieve";

const USAGE = `usage: bun src/query.ts [--mode baseline|corrective|vectorless] [--doc <pageindexDocId>] "<question>"
  --mode  retrieval strategy (default: baseline)
  --doc   PageIndex document ID, required for vectorless mode`;

const MODES = ["baseline", "corrective", "vectorless"] as const;
type Mode = (typeof MODES)[number];

function fail(message: string): never {
  console.error(`${message}\n${USAGE}`);
  process.exit(1);
}

let parsed;
try {
  parsed = parseArgs({
    allowPositionals: true,
    options: {
      mode: { type: "string", default: "baseline" },
      doc: { type: "string" },
    },
  });
} catch (e) {
  fail((e as Error).message);
}
const { values, positionals } = parsed;
const mode = values.mode as Mode;
const question = positionals.join(" ").trim();

if (!MODES.includes(mode)) fail(`unknown mode: ${values.mode}`);
if (!question) fail("question is required");

if (mode === "vectorless" && !values.doc?.trim())
  fail("--doc is required for vectorless mode");

// Each mode yields chunks for generateAnswer plus its own source lines and
// retrieval-side token usage, so the output below is the same for all modes.
type Retrieval = {
  chunks: ContextChunk[];
  sources: string[];
  llmUsage: [label: string, usage: GenerationUsage][];
  embedding: EmbeddingUsage[];
};

async function run(mode: Mode): Promise<Retrieval> {
  if (mode === "baseline") {
    const chunks = await retrieve(question);
    return {
      chunks,
      sources: chunks.map(
        ({ metadata: m, score }) =>
          `${m.documentId} p.${m.pageNumber} chunk ${m.chunkIndex}  (score ${score.toFixed(4)})`,
      ),
      llmUsage: [],
      embedding: [], // retrieve() doesn't report embedding usage
    };
  }
  if (mode === "corrective") {
    const r = await correctiveRetrieve(question);
    return {
      chunks: r.chunks,
      sources: r.chunks.map((c) => {
        const m = c.metadata;
        // Initial chunks carry an RRF score; correction chunks a plain cosine score.
        const score =
          "rrfScore" in c
            ? `rrf ${c.rrfScore.toFixed(4)}`
            : `score ${c.score.toFixed(4)}`;
        return `${m.documentId} p.${m.pageNumber} chunk ${m.chunkIndex}  (${score})`;
      }),
      llmUsage: [
        ["query translation", r.usage.queryTranslation],
        ["HyDE", r.usage.hyde],
        ...r.usage.evaluation.map(
          (u, i) =>
            [`context evaluation ${i + 1}`, u] as [string, GenerationUsage],
        ),
      ],
      embedding: [r.usage.embedding, ...r.usage.correctionEmbedding],
    };
  }
  const r = await vectorlessRetrieve(question, values.doc!.trim());
  return {
    chunks: r.chunks,
    sources: r.chunks.map(
      ({ metadata }) => `${metadata!.documentId} p.${metadata!.pageNumber}`,
    ),
    llmUsage: [["node selection", r.usage.selection]],
    embedding: [],
  };
}

const t0 = performance.now();
const retrieval = await run(mode);
const t1 = performance.now();
const { answer, usage } = await generateAnswer(question, retrieval.chunks);
const t2 = performance.now();

const ms = (n: number) => `${Math.round(n)} ms`;
const tokens = (u: GenerationUsage) =>
  `(${u.model}): ${u.inputTokens} in` +
  (u.cachedInputTokens ? ` (${u.cachedInputTokens} cached)` : "") +
  `, ${u.outputTokens} out` +
  (u.reasoningTokens ? ` (${u.reasoningTokens} reasoning)` : "") +
  `, ${u.totalTokens} total`;

console.log(`\nAnswer:\n${answer}\n`);

console.log("Sources:");
for (const [i, line] of retrieval.sources.entries())
  console.log(`  [${i + 1}] ${line}`);

console.log(`\nTokens ${tokens(usage)}`);
for (const [label, u] of retrieval.llmUsage)
  console.log(`  retrieval, ${label} ${tokens(u)}`);
if (retrieval.embedding.length) {
  const e = retrieval.embedding;
  console.log(
    `  retrieval, embeddings (${e[0]!.model}): ${e.reduce((n, u) => n + u.promptTokens, 0)} tokens`,
  );
}
console.log(
  `Time: ${ms(t2 - t0)} total (retrieval ${ms(t1 - t0)}, generation ${ms(t2 - t1)})`,
);
