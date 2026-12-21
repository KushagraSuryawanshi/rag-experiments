// Reciprocal Rank Fusion: merges ranked lists using only each item's rank,
// so scores from different searches never need to be comparable.
// rrfScore = sum over lists of 1 / (k + rank), rank starting at 1. It is a
// rank-based fusion score (at most lists/(k+1), ~0.016 per list at k=60),
// NOT a cosine similarity.

export const RRF_K = 60; // standard constant from the original RRF paper

export function reciprocalRankFusion<T extends { id: string }>(
  rankings: T[][],
  k = RRF_K,
): { item: T; rrfScore: number }[] {
  const fused = new Map<
    string,
    { item: T; rrfScore: number; bestRank: number }
  >();
  for (const list of rankings) {
    list.forEach((item, i) => {
      const entry = fused.get(item.id);
      const rank = i + 1;
      if (!entry)
        return fused.set(item.id, {
          item,
          rrfScore: 1 / (k + rank),
          bestRank: rank,
        });
      entry.rrfScore += 1 / (k + rank);
      // Keep the copy from the list where it ranked best (e.g. its best cosine).
      if (rank < entry.bestRank) Object.assign(entry, { item, bestRank: rank });
    });
  }
  return [...fused.values()]
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .map(({ item, rrfScore }) => ({ item, rrfScore }));
}
