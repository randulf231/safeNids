import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type DefenseEntry, type DefenseSummary, type Stat as S } from "../api";
import { Card, LoadError, Skeleton, Stat, useAsync } from "../components";
import { className, int, pct } from "../format";
import { useTheme } from "../theme";

const ORDER = ["none", "noise", "adv"] as const;
type Key = (typeof ORDER)[number];
const NAME: Record<Key, string> = { none: "No defense", noise: "Noise injection", adv: "Adversarial training" };

const pm = (s: S | undefined, f: (v: number) => string) =>
  !s || s.mean === null ? "—" : s.n > 1 ? `${f(s.mean)} ± ${f(s.std ?? 0)}` : f(s.mean);

export function Defense() {
  const res = useAsync(api.defense, []);
  return (
    <>
      <h1 style={{ marginTop: 0, marginBottom: 8 }}>Defense</h1>
      <p className="muted" style={{ marginTop: 0, marginBottom: 20, maxWidth: "64ch" }}>
        Each defense adds a moved copy of every attack packet to each training batch, inside the same region the
        attacker can reach. Noise injection moves it at random; adversarial training moves it the worst way, found
        by PGD. Every model is then attacked with PGD at increasing budgets.
      </p>
      {res.error ? <LoadError error={res.error} /> : !res.data ? (
        <div className="grid cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} h={92} />)}</div>
      ) : (
        <DefenseView s={res.data} />
      )}
    </>
  );
}

function DefenseView({ s }: { s: DefenseSummary }) {
  const { chart } = useTheme();
  const keys = ORDER.filter((k) => s.defenses[k]);
  const d = (k: Key) => s.defenses[k] as DefenseEntry;
  const maxEps = s.epsilons[s.epsilons.length - 1];
  const color: Record<Key, string> = { none: chart.muted, noise: chart.accent, adv: chart.good };
  const seeds = Math.min(...keys.map((k) => d(k).runs.length));

  const curve = s.epsilons.map((e, i) => {
    const row: Record<string, number> = { epsilon: e };
    for (const k of keys) row[k] = d(k).attack.pgd[i]?.evasion_rate.mean ?? 0;
    return row;
  });
  const last = (k: Key) => d(k).attack.pgd[d(k).attack.pgd.length - 1];
  const families = Object.keys(d(keys[0]).per_family_pgd_max_eps);

  const rows: { label: string; get: (e: DefenseEntry) => string }[] = [
    { label: "Detection F1, clean", get: (e) => pm(e.clean.detection_f1, (v) => v.toFixed(4)) },
    { label: "False alarms, clean", get: (e) => pm(e.clean.false_positive_rate, (v) => pct(v, 3)) },
    { label: "Macro-F1, clean", get: (e) => pm(e.clean.macro_f1, (v) => v.toFixed(3)) },
    { label: `Evasion, PGD budget ${maxEps}`, get: (e) => pm(e.attack.pgd[e.attack.pgd.length - 1].evasion_rate, (v) => pct(v)) },
    { label: `Detection F1 under PGD ${maxEps}`, get: (e) => pm(e.attack.pgd[e.attack.pgd.length - 1].robust_f1, (v) => v.toFixed(4)) },
    { label: "Latency, one packet", get: (e) => pm(e.cost.latency_ms, (v) => `${v.toFixed(3)} ms`) },
    { label: "Throughput, batched", get: (e) => pm(e.cost.throughput_kpps, (v) => `${Math.round(v)}K/s`) },
    { label: "Training time", get: (e) => pm(e.cost.train_seconds, (v) => `${(v / 60).toFixed(1)} min`) },
    { label: "Peak training memory", get: (e) => pm(e.cost.peak_train_mb, (v) => `${Math.round(v)} MB`) },
    { label: "Best epoch", get: (e) => pm(e.cost.best_epoch, (v) => v.toFixed(1)) },
    { label: "Model size", get: (e) => `${e.cost.model_kb} KB` },
  ];

  return (
    <>
      <div className="grid cols-3">
        {keys.map((k) => (
          <Stat key={k} label={`${NAME[k]}: evasion at budget ${maxEps}`} good={k === "adv"}
                value={pm(last(k).evasion_rate, (v) => pct(v))} />
        ))}
      </div>

      <div className="grid cols-2 section">
        <Card title="Evasion vs. perturbation budget, PGD" aside={<span className="faint">{seeds > 1 ? `mean of ${seeds} seeds` : "1 seed"}</span>}>
          <div style={{ height: 250 }}>
            <ResponsiveContainer>
              <LineChart data={curve} margin={{ top: 8, right: 12, bottom: 2, left: -12 }}>
                <CartesianGrid stroke={chart.grid} vertical={false} />
                <XAxis dataKey="epsilon" stroke={chart.axis} tickLine={false} axisLine={false} fontSize={12} />
                <YAxis stroke={chart.axis} tickLine={false} axisLine={false} fontSize={12} domain={[0, "auto"]}
                       tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                <Tooltip
                  contentStyle={{ background: chart.tooltipBg, border: `1px solid ${chart.tooltipBorder}`, borderRadius: 8, color: chart.text }}
                  labelFormatter={(e) => `Budget ${e}`}
                  formatter={(v, n) => [pct(Number(v)), NAME[n as Key] ?? n]}
                />
                {keys.map((k) => (
                  <Line key={k} type="monotone" dataKey={k} stroke={color[k]} strokeWidth={2}
                        isAnimationActive={false}
                        dot={{ r: 3, fill: color[k], strokeWidth: 0 }} activeDot={{ r: 6 }} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="legend">
            {keys.map((k) => <span key={k}><i style={{ background: color[k] }} />{NAME[k]}</span>)}
          </div>
        </Card>

        <Card title={`Evasion by attack, PGD budget ${maxEps}`}>
          <table className="tbl">
            <thead>
              <tr><th>Attack</th>{keys.map((k) => <th key={k} className="num">{NAME[k]}</th>)}</tr>
            </thead>
            <tbody>
              {families.map((f) => (
                <tr key={f}>
                  <td>{className(f)}</td>
                  {keys.map((k) => {
                    const v = d(k).per_family_pgd_max_eps[f]?.evasion_rate;
                    return <td key={k} className="num">{pm(v, (x) => pct(x, 0))}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      <Card className="section" title="Comparison" aside={<span className="faint">{seeds > 1 ? `mean ± std over ${seeds} seeds` : "1 seed"}</span>}>
        <div style={{ overflowX: "auto" }}>
          <table className="tbl">
            <thead>
              <tr><th />{keys.map((k) => <th key={k} className="num">{NAME[k]}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.label}>
                  <td className="muted">{r.label}</td>
                  {keys.map((k) => <td key={k} className="num">{r.get(d(k))}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Published s={s} />
    </>
  );
}

// Numbers copied from the papers (see paper/literature.md); not re-run here.
const PUBLISHED = [
  { work: "Russo et al. 2024", data: "CIC-Modbus-2023", model: "LSTM", clean: "84.21% accuracy", attack: "Not evaluated", defense: "None" },
  { work: "Omar 2026", data: "CIC-Modbus-2023", model: "CNN, 56,873 params", clean: "98.6% binary accuracy", attack: "Not evaluated", defense: "None" },
  { work: "Galli et al. 2026", data: "CIC-Modbus-2023", model: "DT, RF, HGB", clean: "F1 0.842–1.000", attack: "Detection rate down to 0.000", defense: "None" },
  { work: "Le et al. 2026", data: "RT_IOT2022, Web_IDS23", model: "Residual MLP", clean: "Accuracy 0.987, 0.978", attack: "Attacked accuracy 0.944, 0.760", defense: "AT + noise: 0.970, 0.861" },
];

function Published({ s }: { s: DefenseSummary }) {
  const none = s.defenses.none;
  const adv = s.defenses.adv;
  const maxEps = s.epsilons[s.epsilons.length - 1];
  return (
    <Card className="section" title="Published results" aside={<span className="faint">as reported; metrics and splits differ</span>}>
      <div style={{ overflowX: "auto" }}>
        <table className="tbl">
          <thead>
            <tr><th>Work</th><th>Data</th><th>Model</th><th>Clean</th><th>Under attack</th><th>Defense</th></tr>
          </thead>
          <tbody>
            {PUBLISHED.map((p) => (
              <tr key={p.work}>
                <td>{p.work}</td><td className="muted">{p.data}</td><td className="muted">{p.model}</td>
                <td>{p.clean}</td><td>{p.attack}</td><td>{p.defense}</td>
              </tr>
            ))}
            {none && (
              <tr>
                <td><b>SafeNIDS</b></td>
                <td className="muted">CIC-Modbus-2023</td>
                <td className="muted">MLP, {int(none.cost.params)} params</td>
                <td>F1 {pm(none.clean.detection_f1, (v) => v.toFixed(3))}</td>
                <td>PGD {maxEps} evades {pm(none.attack.pgd[none.attack.pgd.length - 1].evasion_rate, (v) => pct(v))}</td>
                <td>{adv ? `AT: evades ${pm(adv.attack.pgd[adv.attack.pgd.length - 1].evasion_rate, (v) => pct(v))}` : "—"}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
