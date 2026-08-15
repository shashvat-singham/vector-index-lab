import Tuner from "../components/Tuner";

const REPO = "https://github.com/shashvat-singham/vector-index-lab";

export default function Page() {
  return (
    <main className="wrap">
      <header className="masthead">
        <div className="eyebrow">HNSW · recall@10 · pgvector / qdrant parameter transfer</div>
        <h1>Tune your vector index before it touches production.</h1>
        <p className="lede">
          pgvector, Qdrant, Weaviate and pinecone-style services all answer similarity queries with the
          same data structure: HNSW, a hierarchy of proximity graphs with three knobs —{" "}
          <code>m</code>, <code>ef_construction</code> and <code>ef_search</code>. Most teams ship the
          defaults and discover their recall in production, where the queries that miss are invisible.
        </p>
        <p className="lede">
          This page implements HNSW from the paper, builds it in your browser, and grades every
          configuration against exact brute-force ground truth. Pick the operating point you can afford
          on the measured curve, and take the settings that produce it with you — the SQL is on the
          right, ready to paste.
        </p>
        <div className="masthead-links">
          <a href={REPO}>source ↗</a>
          <a href={`${REPO}/blob/main/engine/hnsw.ts`}>hnsw.ts ↗</a>
          <a href={`${REPO}/blob/main/engine/bench.ts`}>bench.ts ↗</a>
          <a href={`${REPO}/blob/main/engine/hnsw.test.ts`}>tests ↗</a>
        </div>
      </header>

      <section>
        <Tuner />
      </section>

      <section>
        <h2>How to read the curve</h2>
        <div className="panel">
          <div className="panel-body">
            <table>
              <tbody>
                {[
                  [
                    "The x-axis is distance computations, not milliseconds",
                    "Wall-clock in a browser measures the JavaScript engine as much as the algorithm. Distance evaluations are the machine-independent cost — they are what your database spends its CPU on, and the counter in the engine ticks on every single one. The milliseconds are in the table too, for this machine, honestly labelled as such."
                  ],
                  [
                    "The dashed line is the alternative",
                    "Exact search computes n distances per query and gets recall 1.0 by definition. Every point on the curve is a claim of the form: for this much recall given up, this much work saved. At small n the honest conclusion is often that exact search is fine — pgvector without an index is not a failure mode, it is a valid operating point."
                  ],
                  [
                    "Geometry moves the curve more than parameters do",
                    "Flip the dataset from clustered to uniform and watch the same index get worse at every ef_search. Clustered data — which is what real embedding spaces look like — gives the upper layers highways between regions. Uniform data gives them nothing to navigate. If your recall in production disappoints, the first suspect is the geometry of your embeddings, not the knobs."
                  ],
                  [
                    "m is a build-time bet, ef_search is a query-time dial",
                    "m and ef_construction are frozen into the graph at build time — changing them means reindexing, which on a big table is an evening. ef_search is per-query and free to change. That asymmetry is why the workflow here is: choose m generously once, then move along the curve with ef_search until the recall/latency trade sits where your product needs it."
                  ]
                ].map(([title, body]) => (
                  <tr key={title}>
                    <td style={{width: 280, textAlign: "left", verticalAlign: "top", color: "var(--accent)"}}>{title}</td>
                    <td style={{textAlign: "left", color: "var(--muted)", paddingLeft: 18, lineHeight: 1.6}}>{body}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section>
        <h2>What this does not show</h2>
        <p className="section-note">The honest limits, in the order they would matter.</p>
        <div className="panel">
          <div className="panel-body">
            <table>
              <tbody>
                {[
                  [
                    "Your embeddings are not these",
                    "The corpus is a seeded mixture of Gaussians on the unit sphere — the right shape, not your distribution. The workflow transfers: index a sample of your real vectors, hold out queries, measure recall the same way. The numbers themselves do not."
                  ],
                  [
                    "10,000 is not 10,000,000",
                    "Search cost in HNSW grows roughly logarithmically with n, so the saving over exact search gets better at scale, not worse. But memory does too — the layer-0 graph alone is 2m links per vector — and build time is the largest number on this page at every size."
                  ],
                  [
                    "Single thread, no SIMD",
                    "pgvector computes distances with vectorised C; this page computes them one multiply at a time in JavaScript. The distance counts are directly comparable. The milliseconds are not, and are reported only against each other."
                  ],
                  [
                    "recall@10 on 200 queries has error bars",
                    "A recall of 0.97 measured on 200 queries is 0.97 ± about 0.01. Points within a percentage point of each other on the curve are the same point; do not choose between them, choose by cost."
                  ],
                  [
                    "Deletes are somebody else's benchmark",
                    "This index is append-only, like the paper's. Real HNSW deployments tombstone deletions and the graph quality decays until a rebuild — if your workload churns, that decay is the number to measure, and it is not on this page."
                  ]
                ].map(([title, body]) => (
                  <tr key={title}>
                    <td style={{width: 240, textAlign: "left", verticalAlign: "top"}}>{title}</td>
                    <td style={{textAlign: "left", color: "var(--muted)", paddingLeft: 18, lineHeight: 1.6}}>{body}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <footer>
        <span>Shashvat Singham · Malkov &amp; Yashunin (2016), implemented and measured</span>
        <span>
          <a href={REPO}>github.com/shashvat-singham/vector-index-lab</a>
        </span>
      </footer>
    </main>
  );
}
