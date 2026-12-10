import { Database, Radar, ShieldCheck, Swords } from "lucide-react";
import { api, defaultRun } from "../api";
import { Skeleton, Stat, useAsync } from "../components";
import { compact, pct } from "../format";

export function Overview() {
  const data = useAsync(api.data, []);
  const runs = useAsync(api.runs, []);
  const latest = defaultRun(runs.data);
  const metrics = useAsync(() => (latest ? api.run(latest.name) : Promise.resolve(undefined)), [latest?.name]);
  const m = metrics.data;

  const stages = [
    { icon: <Database size={18} />, title: "Data", href: "#/data", text: "30M real Modbus packets from 170 substation captures, labeled from attack logs" },
    { icon: <Radar size={18} />, title: "Detector", href: "#/detector", text: "A neural network that reads each packet and flags attacks" },
    { icon: <Swords size={18} />, title: "Attack Lab", href: "#/attack-lab", text: "Crafted packets that still obey Modbus try to sneak past it" },
    { icon: <ShieldCheck size={18} />, title: "Defense", href: "#/defense", text: "Adversarial training hardens the detector, benchmarked over 5 runs" },
  ];

  return (
    <>
      <h1>Overview</h1>
      <section className="explore">
        <div className="pipeline">
          {stages.map((s) => (
            <a key={s.title} className="card stage" href={s.href}>
              <div className="stage-top">
                <span className="stage-icon">{s.icon}</span>
              </div>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </a>
          ))}
        </div>

        <div className="grid cols-4 section">
          {(data.loading && !data.data) || (runs.loading && !runs.data) ? (
            [0, 1, 2, 3].map((i) => <Skeleton key={i} h={92} />)
          ) : (
            <>
              <Stat label="Messages analysed" value={data.data ? compact(data.data.messages) : "–"} />
              <Stat label="Attack messages" value={data.data ? compact(data.data.attack_messages) : "–"} />
              <Stat label="Attacks caught" good value={m ? pct(m.detection.recall) : "–"} />
              <Stat label="False alarms" value={m ? pct(m.detection.false_positive_rate, 2) : "–"} />
            </>
          )}
        </div>
      </section>
    </>
  );
}
