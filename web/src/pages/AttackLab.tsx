import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, defaultRun, type AttackResults, type Meta } from "../api";
import { BarList, Card, LoadError, Skeleton, Stat, useAsync } from "../components";
import { className, pct } from "../format";
import { useTheme } from "../theme";

const MOVE: Record<string, string> = {
  increase: "can only grow (padding, delay)",
  decrease: "can only shrink (slower traffic)",
  either: "attacker sets it freely",
};

export function AttackLab() {
  const runs = useAsync(api.runs, []);
  const [run, setRun] = useState<string>();
  const { chart } = useTheme();
  useEffect(() => {
    if (!run && runs.data?.length) setRun(defaultRun(runs.data)!.name);
  }, [runs.data, run]);
  const res = useAsync(() => (run ? api.attacks(run) : new Promise<never>(() => {})), [run]);
  const meta = useAsync(api.meta, []);

  if (runs.error) return <LoadError error={runs.error} />;
  if (runs.data && runs.data.length === 0) return <LoadError error="No trained model yet" />;
  const a: AttackResults | undefined = res.data;
  const m: Meta | undefined = meta.data;

  return (
    <>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16, flexWrap: "wrap", marginBottom: 8 }}>
        <h1 style={{ margin: 0 }}>Attack Lab</h1>
        {runs.data && runs.data.length > 1 && (
          <select className="input" value={run} onChange={(e) => setRun(e.target.value)} aria-label="Training run">
            {runs.data.map((r) => <option key={r.name} value={r.name}>{r.name}</option>)}
          </select>
        )}
      </div>
      <p className="muted" style={{ marginTop: 0, marginBottom: 20, maxWidth: "62ch" }}>
        FGSM and PGD perturb only the fields a Modbus attacker can actually change, within the 260-byte frame
        limit. Evasion rate is the share of caught attacks that slip through as benign after the attack.
      </p>

      {res.error ? <LoadError error={res.error} /> : !a ? (
        <div className="grid cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} h={92} />)}</div>
      ) : (
        <AttackView a={a} m={m} chart={chart} />
      )}
    </>
  );
}

function AttackView({ a, m, chart }: { a: AttackResults; m: Meta | undefined; chart: ReturnType<typeof useTheme>["chart"] }) {
  const [eps, setEps] = useState(a.epsilons[a.epsilons.length - 1]);
  const curve = a.epsilons.map((e, i) => ({
    epsilon: e,
    FGSM: a.attacks.fgsm[i]?.evasion_rate ?? 0,
    PGD: a.attacks.pgd[i]?.evasion_rate ?? 0,
  }));
  const point = a.attacks.pgd.find((p) => p.epsilon === eps) ?? a.attacks.pgd[a.attacks.pgd.length - 1];
  const families = Object.entries(point.per_family)
    .map(([k, v]) => ({ key: k, label: className(k), value: v.evasion_rate, n: v.n }))
    .sort((x, y) => y.value - x.value);
  const worst = families[0];

  return (
    <>
      <div className="grid cols-3">
        <Stat label="Attacks the model catches" value={pct(a.clean_detection_recall)} good />
        <Stat label={`Evade at budget ${eps}`} value={pct(point.evasion_rate)} />
        <Stat label="Most evadable attack" value={worst ? `${worst.label} ${pct(worst.value)}` : "—"} />
      </div>

      <div className="grid cols-2 section">
        <Card title="Evasion vs. perturbation budget" aside={<span className="faint">standardized L2</span>}>
          <div style={{ height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={curve} margin={{ top: 8, right: 12, bottom: 2, left: -12 }}>
                <CartesianGrid stroke={chart.grid} vertical={false} />
                <XAxis dataKey="epsilon" stroke={chart.axis} tickLine={false} axisLine={false} fontSize={12} />
                <YAxis stroke={chart.axis} tickLine={false} axisLine={false} fontSize={12} domain={[0, 1]}
                       tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                <Tooltip
                  contentStyle={{ background: chart.tooltipBg, border: `1px solid ${chart.tooltipBorder}`, borderRadius: 8, color: chart.text }}
                  labelFormatter={(e) => `Budget ${e}`}
                  formatter={(v, n) => [pct(Number(v)), n]}
                />
                <Line type="monotone" dataKey="PGD" stroke={chart.critical} strokeWidth={2} dot={{ r: 3, fill: chart.critical, strokeWidth: 0 }} activeDot={{ r: 6 }} isAnimationActive={false} />
                <Line type="monotone" dataKey="FGSM" stroke={chart.accent} strokeWidth={2} dot={{ r: 3, fill: chart.accent, strokeWidth: 0 }} activeDot={{ r: 6 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="legend">
            <span><i style={{ background: chart.critical }} />PGD ({a.pgd_steps} steps)</span>
            <span><i style={{ background: chart.accent }} />FGSM</span>
          </div>
        </Card>

        <Card
          title="Evasion by attack, under PGD"
          aside={
            <select className="input" value={eps} onChange={(e) => setEps(Number(e.target.value))} aria-label="Perturbation budget">
              {a.epsilons.map((e) => <option key={e} value={e}>budget {e}</option>)}
            </select>
          }
        >
          <BarList
            max={1}
            format={(v) => pct(v)}
            rows={families.map((f) => ({
              key: f.key,
              label: f.label,
              value: f.value,
              tone: f.value >= 0.3 ? "critical" : undefined,
              hint: `${f.n} packets`,
            }))}
          />
        </Card>
      </div>

      <div className="grid cols-2 section">
        <Card title="What the attacker may change" aside={<span className="faint">{m ? `${m.mutable_features.length} of ${m.features.length} features` : ""}</span>}>
          {m ? (
            <table className="tbl">
              <tbody>
                {m.mutable_features.map((f) => (
                  <tr key={f.feature}>
                    <td className="mono">{f.feature}</td>
                    <td className="muted">{MOVE[f.move]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <Skeleton h={160} />}
          <p className="faint" style={{ marginBottom: 0 }}>
            Every other feature carries the attack's meaning or the connection's identity and is held fixed.
          </p>
        </Card>

        <Card title="Perturbation budget at this setting">
          <table className="tbl">
            <tbody>
              <tr><td className="muted">Features changed (L0)</td><td className="num">{point.budget.l0_mean.toFixed(1)}</td></tr>
              <tr><td className="muted">Mean L2 (std units)</td><td className="num">{point.budget.l2_mean.toFixed(2)}</td></tr>
              <tr><td className="muted">Max L2</td><td className="num">{point.budget.l2_max.toFixed(2)}</td></tr>
              <tr><td className="muted">Attacks tested</td><td className="num">{a.clean_detected.toLocaleString("en-US")}</td></tr>
              <tr><td className="muted">Seed</td><td className="num">{a.seed}</td></tr>
            </tbody>
          </table>
        </Card>
      </div>
    </>
  );
}
