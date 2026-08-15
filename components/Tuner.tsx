"use client";

/**
 * The whole lab. Build an HNSW index in the browser, sweep efSearch, grade it
 * against exact ground truth, and turn the chosen operating point into
 * settings you can paste into pgvector or Qdrant — the point of measuring
 * anything is being allowed to act on it.
 */
import {useCallback, useEffect, useRef, useState} from "react";
import {makeDataset, type Dataset, type DatasetKind} from "../engine/dataset";
import {HNSW} from "../engine/hnsw";
import {buildIndex, groundTruth, runSweep, EF_SWEEP, K, type SweepPoint} from "../engine/bench";

type Params = {kind: DatasetKind; n: number; m: number; efc: number};
type Report = {
  buildMs: number;
  buildDistances: number;
  layers: number;
  layerCounts: number[];
  meanDegree0: number;
  sweep: SweepPoint[];
  exactDistancesPerQuery: number;
  exactMedianMs: number;
};

const DIM = 64;
const N_QUERIES = 200;

const fmt = (x: number) => x.toLocaleString("en-US", {maximumFractionDigits: 0});
const fmt2 = (x: number) => x.toLocaleString("en-US", {maximumFractionDigits: 2});

/* ------------------------------------------------------------- Pareto chart */

function ParetoChart({report, n, chosen, onChoose}: {report: Report; n: number; chosen: number; onChoose: (ef: number) => void}) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 680;
  const H = 340;
  const PAD = {l: 52, r: 30, t: 18, b: 40};

  const xs = report.sweep.map(p => p.distancesPerQuery);
  const xMin = Math.min(...xs) * 0.8;
  const xMax = n * 1.35;
  const yMin = Math.max(0, Math.min(...report.sweep.map(p => p.recall)) - 0.06);
  const yMax = 1.002;

  const x = (v: number) => PAD.l + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * (H - PAD.t - PAD.b);

  const path = report.sweep.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.distancesPerQuery).toFixed(1)},${y(p.recall).toFixed(1)}`).join(" ");

  const yTicks = [] as number[];
  for (let v = Math.ceil(yMin * 20) / 20; v <= 1.0001; v += 0.05) yTicks.push(Number(v.toFixed(2)));
  const xTicks = [100, 300, 1000, 3000, 10000, 30000].filter(v => v >= xMin && v <= xMax);

  const active = hover ?? chosen;
  const activePoint = report.sweep.find(p => p.efSearch === active);

  return (
    <div className="chart-shell">
      <div className="chart-hint">click a point to adopt it</div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{width: "100%", display: "block"}} role="img" aria-label="Recall against distance computations per query">
        {yTicks.map(v => (
          <g key={v}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} stroke="var(--line-soft)" strokeWidth="1" />
            <text x={PAD.l - 8} y={y(v) + 3} textAnchor="end">{v.toFixed(2)}</text>
          </g>
        ))}
        {xTicks.map(v => (
          <text key={v} x={x(v)} y={H - PAD.b + 16} textAnchor="middle">{v >= 1000 ? `${v / 1000}k` : v}</text>
        ))}
        <text x={PAD.l} y={H - 6} textAnchor="start">distance computations per query (log)</text>
        <text x={14} y={PAD.t + 8} textAnchor="start" transform={`rotate(-90 14 ${PAD.t + 8})`}>{`recall@${K}`}</text>

        {/* Exact search: the line every approximate point must beat. */}
        <line x1={x(n)} x2={x(n)} y1={PAD.t} y2={H - PAD.b} stroke="var(--warn)" strokeWidth="1.5" strokeDasharray="5 5" opacity="0.75" />
        <text x={x(n) - 6} y={PAD.t + 12} textAnchor="end" fill="var(--warn)">exact = {fmt(n)}</text>

        <path d={path} fill="none" stroke="var(--accent)" strokeWidth="2" />
        {report.sweep.map(p => {
          const isChosen = p.efSearch === chosen;
          const isActive = p.efSearch === active;
          return (
            <g key={p.efSearch} style={{cursor: "pointer"}} onMouseEnter={() => setHover(p.efSearch)} onMouseLeave={() => setHover(null)} onClick={() => onChoose(p.efSearch)}>
              <circle cx={x(p.distancesPerQuery)} cy={y(p.recall)} r="13" fill="transparent" />
              <circle cx={x(p.distancesPerQuery)} cy={y(p.recall)} r={isActive ? 6 : 4.5} fill={isChosen ? "var(--accent)" : "var(--panel)"} stroke="var(--accent)" strokeWidth="2" />
              <text x={x(p.distancesPerQuery)} y={y(p.recall) - 11} textAnchor="middle" fill={isActive ? "var(--text)" : "var(--dim)"}>ef {p.efSearch}</text>
            </g>
          );
        })}

        {activePoint && (
          <g pointerEvents="none">
            <rect x={Math.min(x(activePoint.distancesPerQuery) + 12, W - 218)} y={Math.max(y(activePoint.recall) - 62, 6)} width="206" height="56" rx="7" fill="var(--panel-2)" stroke="var(--line)" />
            <text x={Math.min(x(activePoint.distancesPerQuery) + 24, W - 206)} y={Math.max(y(activePoint.recall) - 62, 6) + 19} fill="var(--text)">
              ef_search = {activePoint.efSearch} → recall {activePoint.recall.toFixed(3)}
            </text>
            <text x={Math.min(x(activePoint.distancesPerQuery) + 24, W - 206)} y={Math.max(y(activePoint.recall) - 62, 6) + 37}>
              {fmt(activePoint.distancesPerQuery)} dists · {fmt2(activePoint.medianMs)} ms · {fmt2(n / activePoint.distancesPerQuery)}× less than exact
            </text>
          </g>
        )}
      </svg>
    </div>
  );
}

/* ------------------------------------------------------------------- tuner */

export default function Tuner() {
  const [params, setParams] = useState<Params>({kind: "clustered", n: 5000, m: 8, efc: 100});
  const [pending, setPending] = useState<Params>(params);
  const [progress, setProgress] = useState<string | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [chosenEf, setChosenEf] = useState(64);
  const [copied, setCopied] = useState<string | null>(null);
  const running = useRef(false);

  const rebuild = useCallback(async (p: Params) => {
    if (running.current) return;
    running.current = true;
    setParams(p);
    setReport(null);
    try {
      // Chunked build keeps the tab responsive; everything below is sync math.
      setProgress("generating dataset…");
      await new Promise(r => setTimeout(r, 30));
      const ds: Dataset = makeDataset(p.kind, p.n, DIM, N_QUERIES);

      setProgress(`inserting 0 / ${fmt(p.n)}…`);
      const index = new HNSW(ds.data, ds.dim, p.m, p.efc, (await import("../engine/rng")).mulberry32(42));
      const t0 = performance.now();
      const CHUNK = 400;
      for (let start = 0; start < p.n; start += CHUNK) {
        const end = Math.min(start + CHUNK, p.n);
        for (let id = start; id < end; id++) index.insert(id);
        setProgress(`inserting ${fmt(end)} / ${fmt(p.n)}…`);
        await new Promise(r => setTimeout(r, 0));
      }
      const buildMs = performance.now() - t0;
      const buildDistances = index.distanceComputations;

      setProgress(`exact ground truth for ${N_QUERIES} queries…`);
      await new Promise(r => setTimeout(r, 0));
      const gt = groundTruth(ds);

      setProgress("sweeping ef_search…");
      await new Promise(r => setTimeout(r, 0));
      const {sweep, exactDistancesPerQuery, exactMedianMs} = runSweep(index, ds, gt);

      const s = index.stats();
      setReport({buildMs, buildDistances, layers: s.layers, layerCounts: s.layerCounts, meanDegree0: s.meanDegree0, sweep, exactDistancesPerQuery, exactMedianMs});

      // Default operating point: the cheapest sweep entry at ≥ 0.95 recall.
      const good = sweep.find(pt => pt.recall >= 0.95) ?? sweep[sweep.length - 1];
      setChosenEf(good.efSearch);
    } finally {
      setProgress(null);
      running.current = false;
    }
  }, []);

  useEffect(() => {
    void rebuild(params);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const chosen = report?.sweep.find(p => p.efSearch === chosenEf) ?? null;

  const pgvector = chosen
    ? `-- measured here: recall@${K} = ${chosen.recall.toFixed(3)}, ${fmt(chosen.distancesPerQuery)} distance
-- computations/query vs ${fmt(params.n)} for exact (${fmt2(params.n / chosen.distancesPerQuery)}× less work)
CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops)
  WITH (m = ${params.m}, ef_construction = ${params.efc});

SET hnsw.ef_search = ${chosen.efSearch};`
    : "";

  const qdrant = chosen
    ? `// collection config
"hnsw_config": { "m": ${params.m}, "ef_construct": ${params.efc} }

// per-request
"params": { "hnsw_ef": ${chosen.efSearch} }`
    : "";

  const copy = async (label: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(label);
      setTimeout(() => setCopied(null), 1600);
    } catch {
      /* clipboard unavailable — the text is selectable */
    }
  };

  const dirty = JSON.stringify(pending) !== JSON.stringify(params);

  return (
    <div className="lab">
      <div>
        <div className="panel">
          <div className="panel-head">
            <span className="panel-title">recall@{K} vs work — every point measured against exact ground truth</span>
            {progress && <span className="pill"><span className="spinner" />{progress}</span>}
          </div>
          <div className="panel-body">
            {report ? (
              <ParetoChart report={report} n={params.n} chosen={chosenEf} onChoose={setChosenEf} />
            ) : (
              <div style={{height: 320, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--dim)"}}>
                <span><span className="spinner" />{progress ?? "building…"}</span>
              </div>
            )}
          </div>
        </div>

        {report && (
          <div className="panel" style={{marginTop: 16}}>
            <div className="panel-head">
              <span className="panel-title">the same numbers, as a table</span>
            </div>
            <div className="panel-body" style={{overflowX: "auto"}}>
              <table>
                <thead>
                  <tr>
                    <th>ef_search</th>
                    <th>recall@{K}</th>
                    <th>distances / query</th>
                    <th>median ms</th>
                    <th>vs exact</th>
                  </tr>
                </thead>
                <tbody>
                  {report.sweep.map(p => (
                    <tr key={p.efSearch} onClick={() => setChosenEf(p.efSearch)} style={{cursor: "pointer", background: p.efSearch === chosenEf ? "rgba(139,147,248,0.07)" : undefined}}>
                      <td>{p.efSearch}{p.efSearch === chosenEf ? "  ◀" : ""}</td>
                      <td>{p.recall.toFixed(3)}</td>
                      <td>{fmt(p.distancesPerQuery)}</td>
                      <td>{fmt2(p.medianMs)}</td>
                      <td>{fmt2(params.n / p.distancesPerQuery)}× less work</td>
                    </tr>
                  ))}
                  <tr>
                    <td style={{color: "var(--warn)"}}>exact</td>
                    <td>1.000</td>
                    <td>{fmt(report.exactDistancesPerQuery)}</td>
                    <td>{fmt2(report.exactMedianMs)}</td>
                    <td>—</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      <div>
        <div className="panel">
          <div className="panel-head">
            <span className="panel-title">index parameters</span>
          </div>
          <div className="panel-body">
            <div className="field">
              <div className="field-label"><span>geometry</span></div>
              <div className="row">
                {(["clustered", "uniform"] as DatasetKind[]).map(k => (
                  <button key={k} className={pending.kind === k ? "primary" : ""} onClick={() => setPending({...pending, kind: k})}>{k}</button>
                ))}
              </div>
              <div className="note" style={{marginTop: 6}}>
                clustered ≈ real embeddings (mixture of 24 Gaussians); uniform is the stress test.
              </div>
            </div>
            <div className="field">
              <div className="field-label"><span>vectors (n × {DIM}d)</span></div>
              <div className="row">
                {[2000, 5000, 10000].map(n => (
                  <button key={n} className={pending.n === n ? "primary" : ""} onClick={() => setPending({...pending, n})}>{fmt(n)}</button>
                ))}
              </div>
            </div>
            <div className="field">
              <div className="field-label"><span>m — links per node</span></div>
              <div className="row">
                {[4, 8, 16].map(m => (
                  <button key={m} className={pending.m === m ? "primary" : ""} onClick={() => setPending({...pending, m})}>{m}</button>
                ))}
              </div>
            </div>
            <div className="field">
              <div className="field-label"><span>ef_construction</span></div>
              <div className="row">
                {[40, 100, 200].map(efc => (
                  <button key={efc} className={pending.efc === efc ? "primary" : ""} onClick={() => setPending({...pending, efc})}>{efc}</button>
                ))}
              </div>
            </div>
            <button className="primary" style={{width: "100%"}} disabled={!!progress || !dirty} onClick={() => void rebuild(pending)}>
              {progress ? "measuring…" : dirty ? "rebuild & measure" : "measured"}
            </button>
          </div>
        </div>

        {report && (
          <div className="panel" style={{marginTop: 16}}>
            <div className="panel-head"><span className="panel-title">what got built</span></div>
            <div className="panel-body">
              <table>
                <tbody>
                  <tr><td>build time</td><td>{fmt(report.buildMs)} ms</td></tr>
                  <tr><td>build distance comps</td><td>{fmt(report.buildDistances)}</td></tr>
                  <tr><td>graph layers</td><td>{report.layers}</td></tr>
                  <tr><td>mean degree, layer 0</td><td>{fmt2(report.meanDegree0)}</td></tr>
                  <tr><td>layer occupancy</td><td>{report.layerCounts.map(c => fmt(c)).join(" · ")}</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        )}

        {chosen && (
          <div className="panel" style={{marginTop: 16}}>
            <div className="panel-head">
              <span className="panel-title">take it to production</span>
              <span className="pill good">recall {chosen.recall.toFixed(3)}</span>
            </div>
            <div className="panel-body">
              <div className="field-label" style={{marginBottom: 6}}>
                <span>pgvector</span>
                <button className="tiny" onClick={() => void copy("pg", pgvector)}>{copied === "pg" ? "copied ✓" : "copy"}</button>
              </div>
              <pre style={{whiteSpace: "pre-wrap", fontFamily: "var(--mono)", fontSize: 11.5, background: "#0a0e14", border: "1px solid var(--line-soft)", borderRadius: 7, padding: 10, margin: "0 0 14px", lineHeight: 1.55}}>{pgvector}</pre>
              <div className="field-label" style={{marginBottom: 6}}>
                <span>qdrant</span>
                <button className="tiny" onClick={() => void copy("qd", qdrant)}>{copied === "qd" ? "copied ✓" : "copy"}</button>
              </div>
              <pre style={{whiteSpace: "pre-wrap", fontFamily: "var(--mono)", fontSize: 11.5, background: "#0a0e14", border: "1px solid var(--line-soft)", borderRadius: 7, padding: 10, margin: 0, lineHeight: 1.55}}>{qdrant}</pre>
              <div className="note" style={{marginTop: 10}}>
                Same algorithm, same three knobs. The exact recall on your corpus will differ from this
                synthetic one — the shape of the trade-off and the way to pick a point on it will not.
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
