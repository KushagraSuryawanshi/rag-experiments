import { Worker } from "bullmq";
import { QUEUE_NAME, createWorkerConnection, type DocumentIndexingJob } from "./queue";

const connection = createWorkerConnection();

const worker = new Worker<DocumentIndexingJob>(
  QUEUE_NAME,
  async (job) => {
    console.log(`[worker] job ${job.id}`, job.data);
  },
  { connection },
);

worker.on("failed", (job, err) => console.error(`[worker] job ${job?.id} failed:`, err));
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
