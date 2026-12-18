import { UnrecoverableError, Worker } from "bullmq";
import { chunkDocuments } from "./ingestion/chunk";
import { loadPdf } from "./ingestion/load-pdf";
import { embedTexts } from "./vector/embed";
import { ensureCollection, upsertChunks } from "./vector/qdrant";
import {
  QUEUE_NAME,
  createWorkerConnection,
  type DocumentIndexingJob,
} from "./queue";

await ensureCollection(); // fail fast before taking jobs

const connection = createWorkerConnection();

const worker = new Worker<DocumentIndexingJob>(
  QUEUE_NAME,
  async (job) => {
    const { documentId, filePath } = job.data;
    console.log(`[worker] job ${job.id}`, job.data);

    const pages = await loadPdf(filePath).catch((err) => {
      // A missing file won't appear on retry: fail now instead of retrying.
      if (err?.code === "ENOENT")
        throw new UnrecoverableError(`file not found: ${filePath}`);
      throw err;
    });
    const chunks = await chunkDocuments(pages);
    const { vectors, usage } = await embedTexts(
      chunks.map((c) => c.pageContent),
    );
    const stored = await upsertChunks(documentId, chunks, vectors);
    console.log(
      `[worker] ${documentId}: ${pages.length} pages -> ${chunks.length} chunks -> ` +
        `${usage.promptTokens} tokens in ${usage.requests} requests -> ` +
        `${stored.points} points in ${stored.batches} upserts`,
    );
    // Stored by BullMQ as the job's return value, for later evaluation.
    return {
      documentId,
      chunks: chunks.length,
      embeddingUsage: usage,
      points: stored.points,
    };
  },
  { connection },
);

worker.on("failed", (job, err) =>
  console.error(`[worker] job ${job?.id} failed:`, err),
);
worker.on("error", (err) => console.error("[worker] error:", err));

let shuttingDown = false;
async function shutdown(signal: string) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log(`[worker] ${signal}: finishing active jobs...`);
  try {
    await worker.close(); // stop taking jobs, wait for active ones to finish
    await connection.quit(); // we created this connection, so we close it
    process.exit(0);
  } catch (err) {
    console.error("[worker] shutdown failed:", err);
    process.exit(1);
  }
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
console.log(`[worker] listening on "${QUEUE_NAME}"`);
