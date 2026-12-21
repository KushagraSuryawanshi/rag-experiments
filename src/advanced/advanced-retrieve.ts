import { embedTexts } from "../vector/embed";
import {
  DEFAULT_TOP_K,
  searchByVector,
  type RetrievedChunk,
} from "../vector/retrieve";
import { generateHypotheticalDocument } from "./hyde";
import { translateQuery } from "./query-translation";
import { reciprocalRankFusion } from "./rrf";

// `score` is renamed so the two scores can't be confused.
export type FusedChunk = Omit<RetrievedChunk, "score"> & {
  rrfScore: number; // rank-fusion score across all searches (see rrf.ts)
  cosineScore: number; // cosine similarity from the search where it ranked best
};

// query -> (translation ‖ HyDE) -> dedupe -> one batched embedding call
// -> parallel Qdrant searches -> RRF -> top-k unique chunks.
// The baseline retrieve() is untouched, so both can be evaluated side by side.
export async function advancedRetrieve(
  query: string,
  topK = DEFAULT_TOP_K,
  documentId?: string,
) {
  const [translation, hyde] = await Promise.all([
    translateQuery(query),
    generateHypotheticalDocument(query),
  ]);

  const searchInputs = [
    ...new Set([
      translation.original,
      translation.rewrittenQuery,
      translation.stepBackQuestion,
      ...translation.subQuestions,
      hyde.text,
    ]),
  ];
  const { vectors, usage: embedding } = await embedTexts(searchInputs);
  const rankings = await Promise.all(
    vectors.map((v) => searchByVector(v, topK, documentId)),
  );

  const chunks: FusedChunk[] = reciprocalRankFusion(rankings)
    .slice(0, topK)
    .map(({ item: { score, ...chunk }, rrfScore }) => ({
      ...chunk,
      rrfScore,
      cosineScore: score,
    }));

  return {
    chunks,
    searchInputs,
    usage: { embedding, queryTranslation: translation.usage, hyde: hyde.usage },
  };
}
