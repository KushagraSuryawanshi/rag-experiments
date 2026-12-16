import { Queue } from "bullmq";
import { QUEUE_NAME, createProducerConnection, type DocumentIndexingJob } from "./queue";

const connection = createProducerConnection();

const queue = new Queue<DocumentIndexingJob>(QUEUE_NAME, {
  connection,
  defaultJobOptions: {
    attempts: 3,
    backoff: { type: "exponential", delay: 1000 },
    // Redis runs with noeviction, so cap how many finished jobs are kept.
    removeOnComplete: 1000,
    removeOnFail: 5000,
  },
});
queue.on("error", (err) => console.error("[producer] error:", err));

// Usage: bun src/producer.ts <documentId> <filePath>
const [documentId = "doc-1", filePath = "./docs/example.pdf"] = process.argv.slice(2);

try {
  const job = await queue.add("index", { documentId, filePath });
  console.log(`[producer] enqueued job ${job.id}`, job.data);
} catch (err) {
  console.error("[producer] failed to enqueue:", err);
  process.exitCode = 1;
} finally {
  await queue.close();
  await connection.quit();
}
