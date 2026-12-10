import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, defaultRun } from "../api";
import { BarList, Card, ConfusionMatrix, LoadError, Skeleton, Stat, useAsync } from "../components";
import { CLASS_INFO, className, int, pct } from "../format";
import { useTheme } from "../theme";
import { LiveDemo } from "./LiveDemo";

export function Detector() {
  const runs = useAsync(api.runs, []);
  const [run, setRun] = useState<string>();
  const { chart } = useTheme();
  useEffect(() => {
    if (!run && runs.data?.length) setRun(defaultRun(runs.data)!.name);
  }, [runs.data, run]);
  const metrics = useAsync(() => (run ? api.run(run) : new Promise<never>(() => {})), [run]);

  if (runs.error) return <LoadError error={runs.error} />;
  if (runs.data && runs.data.length === 0) return <LoadError error="No trained model yet" />;
  const m = metrics.data;

  return (
    <>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16, flexWrap: "wrap", marginBottom: 20 }}>
        <h1 style={{ margin: 0 }}>Detector</h1>
        {runs.data && runs.data.length > 1 && (
          <select className="input" value={run} onChange={(e) => setRun(e.target.value)} aria-label="Training run">
            {runs.data.map((r) => <option key={r.name} value={r.name}>{r.name}</option>)}
          </select>
        )}
      </div>

      {metrics.error ? <LoadError error={metrics.error} /> : !m ? (
        <div className="grid cols-5">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} h={92} />)}</div>
      ) : (
        <>
          <div className="grid cols-5">
            <Stat label="Attacks caught" good value={pct(m.detection.recall)} />
            <Stat label="False alarms" value={pct(m.detection.false_positive_rate, 2)} />
            <Stat label="Detection F1" value={m.detection.f1.toFixed(3)} />
            <Stat label="Macro-F1" value={m.macro_f1.toFixed(3)} />
            <Stat label="Latency" value={`${m.cost.latency_ms_single.toFixed(2)} ms`} />
          </div>

          <div className="grid cols-2 section">
            <Card title="F1 by class">
              <BarList
                max={1}
                format={(v) => v.toFixed(2)}
                rows={[...m.per_class].sort((a, b) => b.f1 - a.f1).map((c) => ({
                  key: c.label,
                  label: className(c.label),
                  value: c.f1,
                  tone: c.f1 < 0.6 ? "critical" : undefined,
                  hint: `precision ${c.precision.toFixed(2)} · recall ${c.recall.toFixed(2)} · ${int(c.support)} packets`,
                }))}
              />
            </Card>

            <Card title="Confusion matrix" aside={<span className="faint">% of true class</span>}>
              <ConfusionMatrix labels={m.confusion.labels} matrix={m.confusion.matrix} />
            </Card>
          </div>

          <div className="grid cols-3 section">
            <Card className="span-2" title="Training" aside={<span className="faint">validation macro-F1</span>}>
              <div style={{ height: 230 }}>
                <ResponsiveContainer>
                  <LineChart data={m.history} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
                    <CartesianGrid stroke={chart.grid} vertical={false} />
                    <XAxis dataKey="epoch" stroke={chart.axis} tickLine={false} axisLine={false} fontSize={12} />
                    <YAxis stroke={chart.axis} tickLine={false} axisLine={false} fontSize={12} domain={["auto", "auto"]}
                           tickFormatter={(v: number) => v.toFixed(2)} />
                    <Tooltip
                      contentStyle={{ background: chart.tooltipBg, border: `1px solid ${chart.tooltipBorder}`, borderRadius: 8, color: chart.text }}
                      labelFormatter={(e) => `Epoch ${e}`}
                      formatter={(v) => [Number(v).toFixed(3), "Macro-F1"]}
                    />
                    <ReferenceLine x={m.cost.best_epoch} stroke={chart.axis} strokeDasharray="4 4" />
                    <Line isAnimationActive={false} type="monotone" dataKey="val_macro_f1" stroke={chart.accent} strokeWidth={2}
                          dot={{ r: 3.5, fill: chart.accent, strokeWidth: 0 }} activeDot={{ r: 6 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
            <Card title="Cost">
              <table className="tbl">
                <tbody>
                  <tr><td className="muted">Parameters</td><td className="num">{int(m.cost.params)}</td></tr>
                  <tr><td className="muted">Size</td><td className="num">{m.cost.model_kb} KB</td></tr>
                  <tr><td className="muted">Throughput</td><td className="num">{int(Math.round(m.cost.throughput_kpps_batched))}K pkt/s</td></tr>
                  <tr><td className="muted">Training</td><td className="num">{(m.cost.train_seconds / 60).toFixed(1)} min, CPU</td></tr>
                  <tr><td className="muted">Best epoch</td><td className="num">{m.cost.best_epoch}</td></tr>
                </tbody>
              </table>
            </Card>
          </div>

          <LiveDemo run={m.name} labels={m.confusion.labels.filter((l) => CLASS_INFO[l])} />
        </>
      )}
    </>
  );
}
