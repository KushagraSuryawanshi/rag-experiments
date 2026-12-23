import { correctiveRetrieve } from "./advanced/corrective-retrieve";
import {
  generateAnswer,
  type ContextChunk,
  type GenerationUsage,
} from "./generation/generate-answer";
import type { EmbeddingUsage } from "./vector/embed";
import { retrieve } from "./vector/retrieve";
import { vectorlessRetrieve } from "./vectorless/vectorless-retrieve";

// One RAG run (retrieve + generateAnswer) for any mode, with the same result
// shape for all of them. Shared by the query CLI and the eval runner.

export const MODES = ["baseline", "corrective", "vectorless"] as const;
export type Mode = (typeof MODES)[number];

export interface RagOptions {
  vectorDocumentId?: string; // Qdrant documentId filter (baseline, corrective); unset = all documents
  pageindexDocumentId?: string; // required for vectorless
}

export interface RagResult {
  answer: string;
  chunks: ContextChunk[]; // the mode's own chunk objects (ids, scores kept at runtime)
  sources: string[]; // one display line per chunk
  usage: {
    generation: GenerationUsage;
    retrieval: [label: string, usage: GenerationUsage][];
    embedding: EmbeddingUsage[];
  };
  latencyMs: { retrieval: number; generation: number; total: number };
}

type Retrieval = Pick<RagResult, "chunks" | "sources"> & {
  llmUsage: RagResult["usage"]["retrieval"];
  embedding: EmbeddingUsage[];
};

async function retrieveFor(mode: Mode, question: string, opts: RagOptions): Promise<Retrieval> {
  if (mode === "baseline") {
    const { chunks, usage } = await retrieve(question, undefined, opts.vectorDocumentId);
    return {
      chunks,
      sources: chunks.map(
        ({ metadata: m, score }) =>
          `${m.documentId} p.${m.pageNumber} chunk ${m.chunkIndex}  (score ${score.toFixed(4)})`,
      ),
      llmUsage: [],
      embedding: [usage],
    };
  }
  if (mode === "corrective") {
    const r = await correctiveRetrieve(question, undefined, opts.vectorDocumentId);
    return {
      chunks: r.chunks,
      sources: r.chunks.map((c) => {
        const m = c.metadata;
        // Initial chunks carry an RRF score; correction chunks a plain cosine score.
        const score = "rrfScore" in c ? `rrf ${c.rrfScore.toFixed(4)}` : `score ${c.score.toFixed(4)}`;
        return `${m.documentId} p.${m.pageNumber} chunk ${m.chunkIndex}  (${score})`;
      }),
      llmUsage: [
        ["query translation", r.usage.queryTranslation],
        ["HyDE", r.usage.hyde],
        ...r.usage.evaluation.map(
          (u, i) => [`context evaluation ${i + 1}`, u] as [string, GenerationUsage],
        ),
      ],
      embedding: [r.usage.embedding, ...r.usage.correctionEmbedding],
    };
  }
  if (!opts.pageindexDocumentId) throw new Error("vectorless mode needs a PageIndex document ID");
 
  const r = await vectorlessRetrieve(question, opts.pageindexDocumentId);
  return {
    chunks: r.chunks,
    sources: r.chunks.map(({ metadata }) => `${metadata!.documentId} p.${metadata!.pageNumber}`),
    llmUsage: [["node selection", r.usage.selection]],
    embedding: [],
  };
}

export async function runRag(mode: Mode, question: string, opts: RagOptions = {}): Promise<RagResult> {
  const t0 = performance.now();
  const { chunks, sources, llmUsage, embedding } = await retrieveFor(mode, question, opts);
  const t1 = performance.now();
  const { answer, usage } = await generateAnswer(question, chunks);
  const t2 = performance.now();
  return {
    answer,
    chunks,
    sources,
    usage: { generation: usage, retrieval: llmUsage, embedding },
    latencyMs: { retrieval: t1 - t0, generation: t2 - t1, total: t2 - t0 },
  };
}
