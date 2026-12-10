import { useEffect, useState, type ReactNode } from "react";
import { ServerCrash } from "lucide-react";
import { className, int, pct } from "./format";
import { useTheme } from "./theme";

// ---------- data loading ----------
export type Async<T> = { data?: T; error?: string; loading: boolean };

export function useAsync<T>(load: () => Promise<T>, deps: unknown[]): Async<T> {
  const [state, setState] = useState<Async<T>>({ loading: true });
  useEffect(() => {
    let live = true;
    setState((s) => ({ data: s.data, loading: true }));
    load()
      .then((data) => live && setState({ data, loading: false }))
      .catch((e: Error) => live && setState({ error: e.message, loading: false }));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}

export function LoadError({ error }: { error: string }) {
  const offline = /fetch|Failed|NetworkError|502|504/i.test(error);
  return (
    <div className="card empty">
      <ServerCrash size={26} color="var(--critical)" />
      <b>{offline ? "Can't reach the API" : "Data not available"}</b>
      <span className="faint">
        {offline ? <>Start it: <span className="mono">python -m uvicorn nids.api:app --app-dir src --port 8000</span></> : error}
      </span>
    </div>
  );
}

export function Skeleton({ h = 120 }: { h?: number }) {
  return <div className="skeleton" style={{ height: h }} />;
}

// ---------- layout atoms ----------
export function Card({ title, aside, children, className: cls = "" }: {
  title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`card ${cls}`}>
      {(title || aside) && (
        <div className="card-head">
          {title && <h2>{title}</h2>}
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, good }: { label: string; value: ReactNode; good?: boolean }) {
  return (
    <div className="card stat">
      <span className="stat-label">{label}</span>
      <span className={`stat-value ${good ? "good" : ""}`}>{value}</span>
    </div>
  );
}

// ---------- tooltip ----------
export function useTip() {
  const [tip, setTip] = useState<{ x: number; y: number; body: ReactNode } | null>(null);
  const show = (e: React.MouseEvent, body: ReactNode) => setTip({ x: e.clientX, y: e.clientY, body });
  const hide = () => setTip(null);
  const left = tip ? Math.min(tip.x + 14, window.innerWidth - 270) : 0;
  const node = tip ? <div className="tip" style={{ left, top: tip.y + 14 }}>{tip.body}</div> : null;
  return { show, hide, node };
}

// ---------- horizontal bar list ----------
export function BarList({ rows, format, log = false, max }: {
  rows: { key: string; label: string; value: number; hint?: ReactNode; tone?: "good" | "critical" }[];
  format: (v: number) => string;
  log?: boolean;
  max?: number;
}) {
  const tip = useTip();
  const top = max ?? Math.max(...rows.map((r) => r.value), 1e-9);
  const scale = (v: number) => (log ? Math.log10(Math.max(v, 1)) / Math.log10(Math.max(top, 10)) : v / top);
  return (
    <div className="bars">
      {rows.map((r) => (
        <div
          key={r.key}
          className="bar-row"
          onMouseMove={(e) => tip.show(e, <><b>{r.label}</b><br />{format(r.value)}{r.hint && <><br /><span className="faint">{r.hint}</span></>}</>)}
          onMouseLeave={tip.hide}
        >
          <span className="name">{r.label}</span>
          <div className="bar-track">
            <div className={`bar-fill ${r.tone ?? ""}`} style={{ width: `${Math.max(scale(r.value), 0) * 100}%` }} />
          </div>
          <span className="value">{format(r.value)}</span>
        </div>
      ))}
      {tip.node}
    </div>
  );
}

// ---------- confusion matrix ----------
export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const tip = useTip();
  const { chart } = useTheme();
  const n = labels.length;
  return (
    <div className="cm-wrap">
      <div className="cm" style={{ gridTemplateColumns: `140px repeat(${n}, minmax(0, 1fr))` }}>
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return [
            <div key={`r${i}`} className="cm-row-label">{className(labels[i])}</div>,
            ...row.map((v, j) => {
              const share = v / total;
              const alpha = v === 0 ? 0 : 0.12 + 0.88 * share;
              return (
                <div
                  key={`${i}-${j}`}
                  className="cm-cell"
                  style={v ? { background: `rgba(${chart.accentRgb},${alpha})`, color: share > 0.45 ? "#fff" : "var(--text-2)" } : undefined}
                  onMouseMove={(e) => tip.show(e, <>
                    True <b>{className(labels[i])}</b><br />Predicted <b>{className(labels[j])}</b><br />
                    {int(v)} packets · {pct(share)}
                  </>)}
                  onMouseLeave={tip.hide}
                >
                  {v && share >= 0.01 ? Math.round(share * 100) : ""}
                </div>
              );
            }),
          ];
        })}
        <div />
        {labels.map((l) => <div key={`c${l}`} className="cm-col-label">{className(l)}</div>)}
      </div>
      {tip.node}
    </div>
  );
}
