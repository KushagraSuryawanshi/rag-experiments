import { generateAnswer } from "./generation/generate-answer";
import { retrieve } from "./vector/retrieve";

// Usage: bun src/query.ts "<question>"
const question = process.argv.slice(2).join(" ").trim();
if (!question) {
  console.error('usage: bun src/query.ts "<question>"');
  process.exit(1);
}

const t0 = performance.now();
const chunks = await retrieve(question);
const t1 = performance.now();
const { answer, usage } = await generateAnswer(question, chunks);
const t2 = performance.now();

const ms = (n: number) => `${Math.round(n)} ms`;

console.log(`\nAnswer:\n${answer}\n`);

console.log("Sources:");
for (const [i, c] of chunks.entries()) {
  const { documentId, pageNumber, chunkIndex } = c.metadata;
  console.log(`  [${i + 1}] ${documentId} p.${pageNumber} chunk ${chunkIndex}  (score ${c.score.toFixed(4)})`);
}

console.log(
  `\nTokens (${usage.model}): ${usage.inputTokens} in` +
    (usage.cachedInputTokens ? ` (${usage.cachedInputTokens} cached)` : "") +
    `, ${usage.outputTokens} out` +
    (usage.reasoningTokens ? ` (${usage.reasoningTokens} reasoning)` : "") +
    `, ${usage.totalTokens} total`,
);
console.log(`Time: ${ms(t2 - t0)} total (retrieval ${ms(t1 - t0)}, generation ${ms(t2 - t1)})`);
