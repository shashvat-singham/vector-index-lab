# Vector Index Lab

**Tune pgvector's HNSW parameters against measured recall, before the index touches production.**

▶ **Live: https://vector-index-lab.vercel.app**

---

## What it is

pgvector, Qdrant and Weaviate all answer approximate nearest-neighbour queries with HNSW
(Malkov & Yashunin, 2016) under three knobs: `m`, `ef_construction`, `ef_search`. Most teams ship
the defaults and meet their recall in production, where the queries that miss are invisible.

This repo implements HNSW from the paper in TypeScript — the geometric level assignment, the
best-first beam search, and the diversity *heuristic* for neighbour selection (Algorithm 4) that
naive implementations replace with "closest M" and then wonder why clustered data breaks — and
benchmarks it in the browser against exact brute-force ground truth:

- **recall@10** per configuration, averaged over 200 held-out queries
- **distance computations per query** as the machine-independent cost (a counter ticks on every
  single distance evaluation — wall-clock in a browser measures the JIT as much as the algorithm)
- an **exact-search baseline** on the same axes, because "approximate" is only meaningful
  relative to what exact costs

Pick an operating point on the Pareto curve and the page hands you the settings that produce it:

```sql
CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops)
  WITH (m = 8, ef_construction = 100);

SET hnsw.ef_search = 64;
```

## What the measurement shows

- **Geometry moves the curve more than parameters do.** The same index at the same settings loses
  recall at every `ef_search` when the data goes from clustered (mixture of Gaussians — the shape
  real embedding spaces have) to uniform on the sphere. If production recall disappoints, suspect
  the embedding geometry before the knobs.
- **`m` is a build-time bet; `ef_search` is a query-time dial.** Changing `m` means reindexing.
  The workflow the page encodes: choose `m` once, generously, then move along the curve with
  `ef_search`.
- **At small n, exact search is a valid operating point.** The dashed line is not embarrassment,
  it is the alternative — and below a few tens of thousands of vectors it often wins.

## Honest limits

Synthetic geometry, not your embeddings (the workflow transfers; the numbers don't). 10k vectors,
not 10M (search scales ~log n; memory and build time don't disappear). Single-threaded JS
distances, so milliseconds are only compared with each other — distance counts are the portable
number. Append-only: real deployments tombstone deletes and decay until rebuild, which is a
different benchmark.

## Run it

```bash
npm install
npm run dev     # the lab
npm test        # recall against ground truth, heap/selection invariants, level distribution
```

Everything is seeded (mulberry32); every number in the UI re-derives identically on clone.
