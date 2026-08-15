/**
 * The measurement. Build once, then sweep efSearch and grade every point
 * against exact ground truth.
 *
 * Recall@k is computed per query as |approx ∩ exact| / k and averaged. Cost is
 * reported two ways: distance computations (machine-independent, the honest
 * number) and median wall-clock (what a user of this machine feels). The
 * exact-search baseline appears on the same axes, because "approximate" is
 * only interesting relative to what exact costs.
 */
import {HNSW, type SearchResult} from "./hnsw";
import {exactSearch} from "./exact";
import type {Dataset} from "./dataset";
import {mulberry32} from "./rng";

export const EF_SWEEP = [4, 8, 16, 32, 64, 128, 256];
export const K = 10;

export type SweepPoint = {
  efSearch: number;
  recall: number;
  distancesPerQuery: number;
  medianMs: number;
};

export type BenchReport = {
  buildMs: number;
  buildDistances: number;
  layers: number;
  layerCounts: number[];
  meanDegree0: number;
  sweep: SweepPoint[];
  exactDistancesPerQuery: number;
  exactMedianMs: number;
};

export function buildIndex(ds: Dataset, m: number, efConstruction: number, seed = 42, onProgress?: (done: number) => void): {index: HNSW; buildMs: number; buildDistances: number} {
  const index = new HNSW(ds.data, ds.dim, m, efConstruction, mulberry32(seed));
  const t0 = performance.now();
  for (let id = 0; id < ds.n; id++) {
    index.insert(id);
    if (onProgress && id % 500 === 0) onProgress(id);
  }
  return {index, buildMs: performance.now() - t0, buildDistances: index.distanceComputations};
}

export function groundTruth(ds: Dataset): SearchResult[][] {
  const gt: SearchResult[][] = [];
  for (let qi = 0; qi < ds.nQueries; qi++) {
    gt.push(exactSearch(ds.data, ds.n, ds.dim, ds.queries, qi * ds.dim, K));
  }
  return gt;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[s.length >> 1];
}

export function runSweep(index: HNSW, ds: Dataset, gt: SearchResult[][]): {sweep: SweepPoint[]; exactDistancesPerQuery: number; exactMedianMs: number} {
  const sweep: SweepPoint[] = [];
  for (const ef of EF_SWEEP) {
    let hits = 0;
    const times: number[] = [];
    const before = index.distanceComputations;
    for (let qi = 0; qi < ds.nQueries; qi++) {
      const t0 = performance.now();
      const found = index.search(ds.queries, qi * ds.dim, K, ef);
      times.push(performance.now() - t0);
      const truth = new Set(gt[qi].map(r => r.id));
      for (const r of found) if (truth.has(r.id)) hits++;
    }
    sweep.push({
      efSearch: ef,
      recall: hits / (ds.nQueries * K),
      distancesPerQuery: (index.distanceComputations - before) / ds.nQueries,
      medianMs: median(times)
    });
  }

  // Exact baseline timing, measured the same way rather than asserted.
  const times: number[] = [];
  for (let qi = 0; qi < ds.nQueries; qi++) {
    const t0 = performance.now();
    exactSearch(ds.data, ds.n, ds.dim, ds.queries, qi * ds.dim, K);
    times.push(performance.now() - t0);
  }
  return {sweep, exactDistancesPerQuery: ds.n, exactMedianMs: median(times)};
}
