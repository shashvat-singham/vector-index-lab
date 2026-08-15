/**
 * HNSW, from the paper, in TypeScript.
 *
 * Malkov & Yashunin (2016): a hierarchy of proximity graphs. Every point gets
 * a level from a geometric distribution; the sparse upper layers act as
 * highways, the dense bottom layer (with 2M links instead of M) carries the
 * final approach. A query greedily descends the hierarchy and then runs a
 * best-first beam of width `efSearch` on layer 0.
 *
 * Two details that implementations often skip and this one does not:
 *
 *  - Neighbour selection is the paper's *heuristic* (Algorithm 4), not
 *    "closest M". A candidate is taken only if it is closer to the query than
 *    to every neighbour already taken, which is what keeps links pointing in
 *    genuinely different directions and keeps clustered data navigable.
 *
 *  - Every distance evaluation increments a counter. Wall-clock in a browser
 *    measures the JIT as much as the algorithm; distance computations are the
 *    machine-independent cost, and they are what the charts report.
 */

export type SearchResult = {id: number; dist: number};

/** Max-heap over distance keyed pairs, used as the bounded result set. */
class MaxHeap {
  dists: number[] = [];
  ids: number[] = [];
  get size() {
    return this.dists.length;
  }
  peekDist() {
    return this.dists[0];
  }
  push(dist: number, id: number) {
    const d = this.dists;
    const n = this.ids;
    d.push(dist);
    n.push(id);
    let i = d.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (d[p] >= d[i]) break;
      [d[p], d[i]] = [d[i], d[p]];
      [n[p], n[i]] = [n[i], n[p]];
      i = p;
    }
  }
  pop() {
    const d = this.dists;
    const n = this.ids;
    const top = {dist: d[0], id: n[0]};
    const lastD = d.pop() as number;
    const lastI = n.pop() as number;
    if (d.length > 0) {
      d[0] = lastD;
      n[0] = lastI;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < d.length && d[l] > d[m]) m = l;
        if (r < d.length && d[r] > d[m]) m = r;
        if (m === i) break;
        [d[m], d[i]] = [d[i], d[m]];
        [n[m], n[i]] = [n[i], n[m]];
        i = m;
      }
    }
    return top;
  }
}

/** Min-heap: the candidate frontier. Same array pair, inverted comparisons. */
class MinHeap {
  dists: number[] = [];
  ids: number[] = [];
  get size() {
    return this.dists.length;
  }
  peekDist() {
    return this.dists[0];
  }
  push(dist: number, id: number) {
    const d = this.dists;
    const n = this.ids;
    d.push(dist);
    n.push(id);
    let i = d.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (d[p] <= d[i]) break;
      [d[p], d[i]] = [d[i], d[p]];
      [n[p], n[i]] = [n[i], n[p]];
      i = p;
    }
  }
  pop() {
    const d = this.dists;
    const n = this.ids;
    const top = {dist: d[0], id: n[0]};
    const lastD = d.pop() as number;
    const lastI = n.pop() as number;
    if (d.length > 0) {
      d[0] = lastD;
      n[0] = lastI;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < d.length && d[l] < d[m]) m = l;
        if (r < d.length && d[r] < d[m]) m = r;
        if (m === i) break;
        [d[m], d[i]] = [d[i], d[m]];
        [n[m], n[i]] = [n[i], n[m]];
        i = m;
      }
    }
    return top;
  }
}

export class HNSW {
  readonly m: number;
  readonly mMax0: number;
  readonly efConstruction: number;
  private readonly mL: number;
  private readonly dim: number;
  private readonly data: Float32Array;

  /** links[level][id] -> neighbour ids. Upper levels exist only for tall nodes. */
  private links: Int32Array[][] = [];
  private levelOf: number[] = [];
  private entry = -1;
  private top = -1;
  count = 0;

  /** The honest cost meter: every call to distance() ticks it. */
  distanceComputations = 0;

  constructor(data: Float32Array, dim: number, m: number, efConstruction: number, private rng: () => number) {
    this.data = data;
    this.dim = dim;
    this.m = m;
    this.mMax0 = 2 * m;
    this.efConstruction = efConstruction;
    this.mL = 1 / Math.log(m);
  }

  /** Cosine distance on unit vectors: 1 − dot. */
  private distance(id: number, q: Float32Array, qOffset: number): number {
    this.distanceComputations++;
    const base = id * this.dim;
    let dot = 0;
    for (let i = 0; i < this.dim; i++) dot += this.data[base + i] * q[qOffset + i];
    return 1 - dot;
  }

  private distanceBetween(a: number, b: number): number {
    this.distanceComputations++;
    const ba = a * this.dim;
    const bb = b * this.dim;
    let dot = 0;
    for (let i = 0; i < this.dim; i++) dot += this.data[ba + i] * this.data[bb + i];
    return 1 - dot;
  }

  private randomLevel(): number {
    let u = this.rng();
    if (u === 0) u = 1e-12;
    return Math.floor(-Math.log(u) * this.mL);
  }

  /** Algorithm 2: best-first beam of width ef on one layer. */
  private searchLayer(q: Float32Array, qOffset: number, entry: number, entryDist: number, ef: number, level: number, visited: Set<number>): MaxHeap {
    visited.clear();
    visited.add(entry);
    const candidates = new MinHeap();
    const results = new MaxHeap();
    candidates.push(entryDist, entry);
    results.push(entryDist, entry);

    while (candidates.size > 0) {
      if (candidates.peekDist() > results.peekDist() && results.size >= ef) break;
      const c = candidates.pop();
      const neighbours = this.links[level][c.id];
      for (let i = 0; i < neighbours.length; i++) {
        const e = neighbours[i];
        if (e < 0 || visited.has(e)) continue;
        visited.add(e);
        const d = this.distance(e, q, qOffset);
        if (results.size < ef || d < results.peekDist()) {
          candidates.push(d, e);
          results.push(d, e);
          if (results.size > ef) results.pop();
        }
      }
    }
    return results;
  }

  /**
   * Algorithm 4: take a candidate only if it is closer to the query than to
   * every neighbour already selected — diversity over raw proximity.
   */
  private selectHeuristic(candidates: SearchResult[], m: number): SearchResult[] {
    candidates.sort((a, b) => a.dist - b.dist);
    const selected: SearchResult[] = [];
    for (const c of candidates) {
      if (selected.length >= m) break;
      let ok = true;
      for (const s of selected) {
        if (this.distanceBetween(c.id, s.id) < c.dist) {
          ok = false;
          break;
        }
      }
      if (ok) selected.push(c);
    }
    return selected;
  }

  private heapToArray(heap: MaxHeap): SearchResult[] {
    const out: SearchResult[] = [];
    for (let i = 0; i < heap.dists.length; i++) out.push({id: heap.ids[i], dist: heap.dists[i]});
    return out;
  }

  private scratchVisited = new Set<number>();

  insert(id: number) {
    const level = this.randomLevel();
    this.levelOf[id] = level;
    for (let lc = this.links.length; lc <= level; lc++) this.links.push([]);
    for (let lc = 0; lc <= level; lc++) {
      this.links[lc][id] = new Int32Array(0);
    }
    this.count++;

    if (this.entry === -1) {
      this.entry = id;
      this.top = level;
      return;
    }

    const q = this.data;
    const qOffset = id * this.dim;
    let ep = this.entry;
    let epDist = this.distance(ep, q, qOffset);

    // Greedy descent through layers above the new node's level.
    for (let lc = this.top; lc > level; lc--) {
      let changed = true;
      while (changed) {
        changed = false;
        const neighbours = this.links[lc][ep];
        for (let i = 0; i < neighbours.length; i++) {
          const e = neighbours[i];
          if (e < 0) continue;
          const d = this.distance(e, q, qOffset);
          if (d < epDist) {
            epDist = d;
            ep = e;
            changed = true;
          }
        }
      }
    }

    // Beam search + heuristic linking on each layer at or below the level.
    for (let lc = Math.min(this.top, level); lc >= 0; lc--) {
      const found = this.searchLayer(q, qOffset, ep, epDist, this.efConstruction, lc, this.scratchVisited);
      const candidates = this.heapToArray(found);
      const mMax = lc === 0 ? this.mMax0 : this.m;
      const neighbours = this.selectHeuristic(candidates, this.m);

      this.links[lc][id] = Int32Array.from(neighbours.map(s => s.id));
      for (const s of neighbours) {
        const current = this.links[lc][s.id];
        if (current.length < mMax) {
          const grown = new Int32Array(current.length + 1);
          grown.set(current);
          grown[current.length] = id;
          this.links[lc][s.id] = grown;
        } else {
          // Over-full: re-select from existing links plus the newcomer.
          const pool: SearchResult[] = [{id, dist: s.dist}];
          for (let i = 0; i < current.length; i++) {
            pool.push({id: current[i], dist: this.distanceBetween(s.id, current[i])});
          }
          this.links[lc][s.id] = Int32Array.from(this.selectHeuristic(pool, mMax).map(x => x.id));
        }
      }

      // Best candidate seeds the next layer down.
      let best = candidates[0];
      for (const c of candidates) if (c.dist < best.dist) best = c;
      ep = best.id;
      epDist = best.dist;
    }

    if (level > this.top) {
      this.top = level;
      this.entry = id;
    }
  }

  search(q: Float32Array, qOffset: number, k: number, efSearch: number): SearchResult[] {
    if (this.entry === -1) return [];
    let ep = this.entry;
    let epDist = this.distance(ep, q, qOffset);
    for (let lc = this.top; lc > 0; lc--) {
      let changed = true;
      while (changed) {
        changed = false;
        const neighbours = this.links[lc][ep];
        for (let i = 0; i < neighbours.length; i++) {
          const e = neighbours[i];
          if (e < 0) continue;
          const d = this.distance(e, q, qOffset);
          if (d < epDist) {
            epDist = d;
            ep = e;
            changed = true;
          }
        }
      }
    }
    const results = this.searchLayer(q, qOffset, ep, epDist, Math.max(efSearch, k), 0, this.scratchVisited);
    const arr = this.heapToArray(results);
    arr.sort((a, b) => a.dist - b.dist);
    return arr.slice(0, k);
  }

  /** Structure facts for the page: layer occupancy and mean degree. */
  stats() {
    const layerCounts: number[] = [];
    for (let lc = 0; lc < this.links.length; lc++) {
      let c = 0;
      for (const l of this.links[lc]) if (l !== undefined) c++;
      layerCounts.push(c);
    }
    let degreeSum = 0;
    let nodes = 0;
    for (const l of this.links[0]) {
      if (l === undefined) continue;
      degreeSum += l.length;
      nodes++;
    }
    return {layers: this.links.length, layerCounts, meanDegree0: nodes ? degreeSum / nodes : 0};
  }
}
