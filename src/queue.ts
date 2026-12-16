import { Redis } from "ioredis";

export const QUEUE_NAME = "document-indexing";

export interface DocumentIndexingJob {
  documentId: string;
  filePath: string;
}

const REDIS_URL = process.env.REDIS_URL ?? "redis://127.0.0.1:6379";

// Producer: ioredis defaults, so a command fails after a bounded number of
// retries instead of blocking the caller forever while Redis is down.
export const createProducerConnection = () => new Redis(REDIS_URL);

// Worker: BullMQ waits on blocking commands, so it requires
// maxRetriesPerRequest: null (keep retrying through reconnects, never time out).
export const createWorkerConnection = () =>
  new Redis(REDIS_URL, { maxRetriesPerRequest: null });
