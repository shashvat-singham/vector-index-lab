/**
 * Ground truth. Brute force over every vector — the answer HNSW is graded
 * against, and the cost line every approximate result has to justify itself
 * over. There is no approximation in here on purpose.
 */
import type {SearchResult} from "./hnsw";

export function exactSearch(data: Float32Array, n: number, dim: number, q: Float32Array, qOffset: number, k: number): SearchResult[] {
  // Bounded insertion sort into a k-slot buffer: O(n·k) worst case but k is
  // small and this stays allocation-free per candidate.
  const ids = new Int32Array(k).fill(-1);
  const dists = new Float64Array(k).fill(Infinity);
  for (let id = 0; id < n; id++) {
    const base = id * dim;
    let dot = 0;
    for (let i = 0; i < dim; i++) dot += data[base + i] * q[qOffset + i];
    const d = 1 - dot;
    if (d >= dists[k - 1]) continue;
    let at = k - 1;
    while (at > 0 && dists[at - 1] > d) {
      dists[at] = dists[at - 1];
      ids[at] = ids[at - 1];
      at--;
    }
    dists[at] = d;
    ids[at] = id;
  }
  const out: SearchResult[] = [];
  for (let i = 0; i < k && ids[i] >= 0; i++) out.push({id: ids[i], dist: dists[i]});
  return out;
}
