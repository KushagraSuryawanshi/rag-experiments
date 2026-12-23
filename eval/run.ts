import { appendFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { MODES, runRag } from "../src/rag";
import { COLLECTION_NAME, qdrant } from "../src/vector/qdrant";
import { getDocumentStructure } from "../src/vectorless/pageindex";

// Runs every dataset question through each RAG mode, one at a time, and
// appends one JSONL record per (question, mode). No answer judging here.
// Usage: bun eval/run.ts --vector-doc <qdrantDocId> --pageindex-doc <pageindexDocId> [--limit N]

export interface Question {
  id: string;
  category: string;
  answerable: boolean;
  question: string;
  expectedAnswer: string;
  relevantPages: number[];
  pageMatch: "any" | "all" | null;
}

// "any": one relevant page retrieved is enough; "all": every one is needed.
export function matchPages(
  q: Pick<Question, "relevantPages" | "pageMatch">,
  retrievedPages: number[],
) {
  if (q.pageMatch === null) return null; // unanswerable: nothing to match
  const matchedPages = q.relevantPages.filter((p) =>
    retrievedPages.includes(p),
  );
  const hit =
    q.pageMatch === "any"
      ? matchedPages.length > 0
      : matchedPages.length === q.relevantPages.length;
  return { rule: q.pageMatch, matchedPages, hit };
}

const errorMessage = (e: unknown) =>
  e instanceof Error ? e.message : String(e);

if (import.meta.main) {
  const USAGE =
    "usage: bun eval/run.ts --vector-doc <qdrantDocId> --pageindex-doc <pageindexDocId> [--limit N]";
  const fail = (message: string): never => {
    console.error(`${message}\n${USAGE}`);
    process.exit(1);
  };

  let values: {
    "vector-doc"?: string;
    "pageindex-doc"?: string;
    limit?: string;
  } = {};
  try {
    ({ values } = parseArgs({
      options: {
        "vector-doc": { type: "string" },
        "pageindex-doc": { type: "string" },
        limit: { type: "string" },
      },
    }));
  } catch (e) {
    fail(errorMessage(e));
  }
  const vectorDocumentId =
    values["vector-doc"]?.trim() || fail("--vector-doc is required");

  const pageindexDocumentId =
    values["pageindex-doc"]?.trim() || fail("--pageindex-doc is required");

  const limit = values.limit === undefined ? Infinity : Number(values.limit);

  if (!Number.isInteger(limit) && limit !== Infinity)
    fail(`--limit must be a positive integer, got ${values.limit}`);
  if (limit < 1)
    fail(`--limit must be a positive integer, got ${values.limit}`);

  // Fail fast on a wrong ID instead of recording a run of empty retrievals.
  try {
    const { count } = await qdrant.count(COLLECTION_NAME, {
      filter: {
        must: [{ key: "documentId", match: { value: vectorDocumentId } }],
      },
      exact: true,
    });
    if (count === 0)
      fail(`no Qdrant chunks for vector document "${vectorDocumentId}"`);

    await getDocumentStructure(pageindexDocumentId);

  } catch (e) {
    fail(`preflight failed: ${errorMessage(e)}`);
  }

  const dataset = (await Bun.file(
    join(import.meta.dir, "dataset.json"),
  ).json()) as { questions: Question[] };
  const questions = dataset.questions.slice(0, limit);

  const runId = new Date().toISOString().replace(/[:.]/g, "-");
  const outDir = join(import.meta.dir, "results");
  mkdirSync(outDir, { recursive: true });
  const outPath = join(outDir, `run-${runId}.jsonl`);

  let errors = 0;
  for (const q of questions) {
    for (const mode of MODES) {
      const base = {
        runId,
        questionId: q.id,
        category: q.category,
        answerable: q.answerable,
        mode,
        question: q.question,
        expectedAnswer: q.expectedAnswer,
        relevantPages: q.relevantPages,
        documentIds: {
          vector: vectorDocumentId,
          pageindex: pageindexDocumentId,
        },
      };
      const t0 = performance.now();
      let record;
      try {
        const r = await runRag(mode, q.question, {
          vectorDocumentId,
          pageindexDocumentId,
        });
        const retrievedPages = [
          ...new Set(
            r.chunks
              .map((c) => c.metadata?.pageNumber)
              .filter((p) => p !== undefined),
          ),
        ].sort((a, b) => a - b);
        record = {
          ...base,
          answer: r.answer,
          error: null,
          retrievedChunks: r.chunks,
          retrievedPages,
          pageMatch: matchPages(q, retrievedPages),
          usage: r.usage,
          latencyMs: r.latencyMs,
        };
      } catch (e) {
        errors++;
        record = {
          ...base,
          answer: null,
          error: errorMessage(e),
          retrievedChunks: [],
          retrievedPages: [],
          pageMatch: null,
          usage: null,
          latencyMs: { total: performance.now() - t0 },
        };
      }
      // Appended as we go, so a crash or Ctrl-C keeps every finished record.
      appendFileSync(outPath, JSON.stringify(record) + "\n");
      const hit = record.pageMatch
        ? record.pageMatch.hit
          ? "page hit"
          : "page miss"
        : "-";
      console.log(
        `${q.id.padEnd(17)} ${mode.padEnd(10)} ${record.error ? `ERROR ${record.error}` : `${hit}, ${Math.round(record.latencyMs.total)} ms`}`,
      );
    }
  }

  console.log(
    `\n${questions.length * MODES.length} runs, ${errors} errors -> ${outPath}`,
  );
  if (errors) process.exit(1);
}
