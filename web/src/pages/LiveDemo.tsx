import { useState } from "react";
import { Dices, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "../api";
import { BarList, Card, LoadError, Skeleton, useAsync } from "../components";
import { SCENARIO_INFO, className, int, pct } from "../format";

const KEY_FEATURES = [
  "payload_len", "mb_len", "mb_unit", "mb_addr", "mb_qty", "mb_frames", "mb_len_mismatch", "mb_exception",
  "log_dt_prev", "log_resp_latency", "log_rate_1s", "log_tid_jump",
];

export function LiveDemo({ run, labels }: { run: string; labels: string[] }) {
  const [label, setLabel] = useState(labels.includes("delay_response") ? "delay_response" : labels[0]);
  const [seed, setSeed] = useState(0);
  const s = useAsync(() => api.sample(run, label, seed), [run, label, seed]);
  const d = s.data;
  const correct = d && d.predicted === d.true_label;

  return (
    <Card className="section" title="Live check">
      <div className="chips" style={{ marginBottom: 16 }}>
        {labels.map((l) => (
          <button key={l} className={`chip ${l === label ? "active" : ""}`} onClick={() => { setLabel(l); setSeed(0); }}>
            {className(l)}
          </button>
        ))}
      </div>

      {s.error ? <LoadError error={s.error} /> : !d ? <Skeleton h={200} /> : (
        <div className="grid cols-2" style={{ opacity: s.loading ? 0.6 : 1, transition: "opacity .2s" }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div className="verdict">
              <div className={`verdict-icon ${d.is_attack ? "critical" : "good"}`}>
                {d.is_attack ? <ShieldAlert size={22} /> : <ShieldCheck size={22} />}
              </div>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontSize: 16, fontWeight: 650 }}>{className(d.predicted)}</div>
                <div className="faint">{pct(d.confidence)} confidence</div>
              </div>
              <span className={`badge ${correct ? "good" : "critical"}`}>{correct ? "Correct" : "Wrong"}</span>
            </div>
            <BarList
              max={1}
              format={(v) => pct(v)}
              rows={d.probabilities.slice(0, 4).map((p) => ({ key: p.label, label: className(p.label), value: p.p }))}
            />
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
              <span className="faint">
                {SCENARIO_INFO[d.scenario] ?? d.scenario} · {new Date(d.timestamp * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC
              </span>
              <button className="btn" onClick={() => setSeed((x) => x + 1)}><Dices size={16} />Next packet</button>
            </div>
          </div>

          <div className="kv">
            {KEY_FEATURES.map((k) => (
              <div key={k}>
                <div className="k">{k}</div>
                <div className="v">{Number.isInteger(d.features[k]) ? int(d.features[k]) : d.features[k].toFixed(3)}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </Card>
  );
}
