/**
 * Two synthetic geometries, because ANN behaviour depends on geometry more
 * than on anything else.
 *
 * "Clustered" is a mixture of Gaussians on the unit sphere — the shape real
 * embedding spaces tend to have, and the shape HNSW likes: highways between
 * clusters form on the upper layers. "Uniform" is the same points with the
 * cluster structure removed, which is close to the hardest case for any graph
 * index. The gap between the two Pareto curves is the honest headline here.
 *
 * All vectors are unit-normalised, so cosine distance is 1 − dot.
 */
import {mulberry32, gaussian, type Rng} from "./rng";

export type DatasetKind = "clustered" | "uniform";

export type Dataset = {
  kind: DatasetKind;
  n: number;
  dim: number;
  /** Row-major n × dim, unit vectors. */
  data: Float32Array;
  /** Query vectors, drawn fresh — never members of the index. */
  queries: Float32Array;
  nQueries: number;
};

function normalise(v: Float32Array, offset: number, dim: number) {
  let s = 0;
  for (let i = 0; i < dim; i++) s += v[offset + i] * v[offset + i];
  const inv = 1 / Math.sqrt(s || 1);
  for (let i = 0; i < dim; i++) v[offset + i] *= inv;
}

function fillClustered(out: Float32Array, count: number, dim: number, centers: Float32Array, nCenters: number, spread: number, rng: Rng) {
  for (let i = 0; i < count; i++) {
    const c = Math.floor(rng() * nCenters);
    for (let j = 0; j < dim; j++) {
      out[i * dim + j] = centers[c * dim + j] + gaussian(rng) * spread;
    }
    normalise(out, i * dim, dim);
  }
}

function fillUniform(out: Float32Array, count: number, dim: number, rng: Rng) {
  for (let i = 0; i < count; i++) {
    for (let j = 0; j < dim; j++) out[i * dim + j] = gaussian(rng);
    normalise(out, i * dim, dim);
  }
}

export function makeDataset(kind: DatasetKind, n: number, dim: number, nQueries: number, seed = 1337): Dataset {
  const rng = mulberry32(seed);
  const data = new Float32Array(n * dim);
  const queries = new Float32Array(nQueries * dim);

  if (kind === "uniform") {
    fillUniform(data, n, dim, rng);
    fillUniform(queries, nQueries, dim, mulberry32(seed + 1));
  } else {
    const nCenters = 24;
    const centers = new Float32Array(nCenters * dim);
    fillUniform(centers, nCenters, dim, rng);
    fillClustered(data, n, dim, centers, nCenters, 0.18, rng);
    // Queries come from the same mixture — retrieval queries usually look
    // like the corpus. The OOD case is covered by the uniform dataset.
    fillClustered(queries, nQueries, dim, centers, nCenters, 0.18, mulberry32(seed + 1));
  }

  return {kind, n, dim, data, queries, nQueries};
}
