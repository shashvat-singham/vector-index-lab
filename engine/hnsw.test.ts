import {describe, expect, it} from "vitest";
import {HNSW} from "./hnsw";
import {exactSearch} from "./exact";
import {makeDataset} from "./dataset";
import {mulberry32} from "./rng";

const K = 10;

function recallAt(index: HNSW, ds: ReturnType<typeof makeDataset>, ef: number): number {
  let hits = 0;
  for (let qi = 0; qi < ds.nQueries; qi++) {
    const truth = new Set(exactSearch(ds.data, ds.n, ds.dim, ds.queries, qi * ds.dim, K).map(r => r.id));
    for (const r of index.search(ds.queries, qi * ds.dim, K, ef)) {
      if (truth.has(r.id)) hits++;
    }
  }
  return hits / (ds.nQueries * K);
}

describe("HNSW against exact ground truth", () => {
  it("reaches ≥0.98 recall@10 at ef=256 on clustered data", () => {
    const ds = makeDataset("clustered", 2000, 32, 50);
    const index = new HNSW(ds.data, ds.dim, 8, 100, mulberry32(7));
    for (let i = 0; i < ds.n; i++) index.insert(i);
    expect(recallAt(index, ds, 256)).toBeGreaterThanOrEqual(0.98);
  });

  it("recall is monotone-ish in efSearch: ef=128 beats ef=4 clearly", () => {
    const ds = makeDataset("uniform", 2000, 32, 50);
    const index = new HNSW(ds.data, ds.dim, 8, 100, mulberry32(7));
    for (let i = 0; i < ds.n; i++) index.insert(i);
    const low = recallAt(index, ds, 4);
    const high = recallAt(index, ds, 128);
    expect(high).toBeGreaterThan(low);
    expect(high).toBeGreaterThanOrEqual(0.9);
  });

  it("does far fewer distance computations than brute force at matched recall", () => {
    const ds = makeDataset("clustered", 4000, 32, 30);
    const index = new HNSW(ds.data, ds.dim, 8, 100, mulberry32(7));
    for (let i = 0; i < ds.n; i++) index.insert(i);
    const before = index.distanceComputations;
    for (let qi = 0; qi < ds.nQueries; qi++) index.search(ds.queries, qi * ds.dim, K, 64);
    const perQuery = (index.distanceComputations - before) / ds.nQueries;
    expect(perQuery).toBeLessThan(ds.n / 4);
  });

  it("search results come back sorted by distance and unique", () => {
    const ds = makeDataset("clustered", 1000, 16, 5);
    const index = new HNSW(ds.data, ds.dim, 8, 80, mulberry32(7));
    for (let i = 0; i < ds.n; i++) index.insert(i);
    const res = index.search(ds.queries, 0, K, 64);
    expect(res.length).toBe(K);
    expect(new Set(res.map(r => r.id)).size).toBe(K);
    for (let i = 1; i < res.length; i++) expect(res[i].dist).toBeGreaterThanOrEqual(res[i - 1].dist);
  });

  it("exactSearch agrees with a full sort", () => {
    const ds = makeDataset("uniform", 500, 8, 3);
    const naive = (qi: number) => {
      const all: {id: number; dist: number}[] = [];
      for (let id = 0; id < ds.n; id++) {
        let dot = 0;
        for (let i = 0; i < ds.dim; i++) dot += ds.data[id * ds.dim + i] * ds.queries[qi * ds.dim + i];
        all.push({id, dist: 1 - dot});
      }
      all.sort((a, b) => a.dist - b.dist);
      return all.slice(0, K).map(r => r.id);
    };
    for (let qi = 0; qi < ds.nQueries; qi++) {
      const fast = exactSearch(ds.data, ds.n, ds.dim, ds.queries, qi * ds.dim, K).map(r => r.id);
      expect(fast).toEqual(naive(qi));
    }
  });

  it("level assignment is geometric: layer counts shrink by roughly 1/ln(m)", () => {
    const ds = makeDataset("uniform", 4000, 8, 1);
    const index = new HNSW(ds.data, ds.dim, 16, 40, mulberry32(11));
    for (let i = 0; i < ds.n; i++) index.insert(i);
    const {layerCounts} = index.stats();
    expect(layerCounts[0]).toBe(ds.n);
    // With m=16, P(level ≥ 1) = e^{-ln 16} = 1/16 — allow generous slack.
    expect(layerCounts[1]).toBeGreaterThan(ds.n / 40);
    expect(layerCounts[1]).toBeLessThan(ds.n / 8);
  });
});
