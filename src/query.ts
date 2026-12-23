import { parseArgs } from "node:util";

import type { GenerationUsage } from "./generation/generate-answer";
import { MODES, runRag, type Mode } from "./rag";

const USAGE = `usage: bun src/query.ts [--mode baseline|corrective|vectorless] [--doc <pageindexDocId>] "<question>"
  --mode  retrieval strategy (default: baseline)
  --doc   PageIndex document ID, required for vectorless mode`;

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

const { answer, sources, usage, latencyMs } = await runRag(mode, question, {
  pageindexDocumentId: values.doc?.trim(),
});

const ms = (n: number) => `${Math.round(n)} ms`;
const tokens = (u: GenerationUsage) =>
  `(${u.model}): ${u.inputTokens} in` +
  (u.cachedInputTokens ? ` (${u.cachedInputTokens} cached)` : "") +
  `, ${u.outputTokens} out` +
  (u.reasoningTokens ? ` (${u.reasoningTokens} reasoning)` : "") +
  `, ${u.totalTokens} total`;

console.log(`\nAnswer:\n${answer}\n`);

console.log("Sources:");
for (const [i, line] of sources.entries()) console.log(`  [${i + 1}] ${line}`);

console.log(`\nTokens ${tokens(usage.generation)}`);
for (const [label, u] of usage.retrieval)
  console.log(`  retrieval, ${label} ${tokens(u)}`);
if (usage.embedding.length) {
  const e = usage.embedding;
  console.log(
    `  retrieval, embeddings (${e[0]!.model}): ${e.reduce((n, u) => n + u.promptTokens, 0)} tokens`,
  );
}
console.log(
  `Time: ${ms(latencyMs.total)} total (retrieval ${ms(latencyMs.retrieval)}, generation ${ms(latencyMs.generation)})`,
);
