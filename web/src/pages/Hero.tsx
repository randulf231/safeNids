import { useEffect, useRef, useState } from "react";
import { ArrowDown, Check, Cpu, Monitor, UserX, X } from "lucide-react";
import { api, type Sample } from "../api";
import { CLASS_INFO, className, pct } from "../format";
import { useMarkSrc } from "../theme";

// Landing hero: pitch on the left, the substation network on the right.
// Devices and IPs are the ones listed in the CIC-Modbus-2023 README.
// The feed is real: each row is a test packet classified by the trained model via /api/sample.

const ATTACKS = Object.keys(CLASS_INFO).filter((l) => l !== "benign");

export function useReducedMotion() {
  const [reduced, setReduced] = useState(() => matchMedia("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    const mq = matchMedia("(prefers-reduced-motion: reduce)");
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

type FeedRow = Sample & { key: number };

/** One real test packet every ~1.8 s: mostly benign polling, every third one an attack. */
function useLiveFeed(run: string | undefined, size = 5) {
  const [rows, setRows] = useState<FeedRow[]>([]);
  const tick = useRef(0);
  useEffect(() => {
    if (!run) return;
    let live = true;
    const pull = async () => {
      if (document.hidden) return;
      const t = tick.current++;
      const label = t % 3 === 2 ? ATTACKS[Math.floor(t / 3) % ATTACKS.length] : "benign";
      try {
        const s = await api.sample(run, label, t);
        if (live) setRows((r) => [{ ...s, key: t }, ...r].slice(0, size));
      } catch {
        /* class missing from the test split, or API hiccup: skip this tick */
      }
    };
    pull();
    const id = window.setInterval(pull, 1800);
    return () => {
      live = false;
      window.clearInterval(id);
    };
  }, [run, size]);
  return rows;
}

// ---------- network picture ----------
type Node = { x: number; y: number; label: string; ip: string; Icon?: typeof Cpu };
const NODES = {
  hmi2: { x: 80, y: 96, label: "Secure SCADA HMI", ip: "185.175.0.2", Icon: Monitor },
  hmi3: { x: 80, y: 256, label: "SCADA HMI", ip: "185.175.0.3", Icon: Monitor },
  nids: { x: 268, y: 176, label: "SafeNIDS", ip: "watches all traffic" },
  ied1a: { x: 460, y: 56, label: "IED1A", ip: "185.175.0.4", Icon: Cpu },
  ied1b: { x: 460, y: 176, label: "IED1B", ip: "185.175.0.5", Icon: Cpu },
  ied4c: { x: 460, y: 296, label: "IED4C", ip: "185.175.0.8", Icon: Cpu },
  attacker: { x: 460, y: 420, label: "Attacker", ip: "185.175.0.7", Icon: UserX },
} satisfies Record<string, Node>;
type NodeId = keyof typeof NODES;

const LINKS: [NodeId, NodeId][] = [
  ["hmi2", "nids"], ["hmi3", "nids"], ["nids", "ied1a"], ["nids", "ied1b"], ["nids", "ied4c"],
];

const path = (...ids: NodeId[]) => ids.map((id, i) => `${i ? "L" : "M"}${NODES[id].x},${NODES[id].y}`).join(" ");

// Benign polls: HMI -> sensor -> IED, and the reply back.
const BENIGN_FLOWS = [
  { d: path("hmi2", "nids", "ied1a"), dur: 3.2, begin: 0 },
  { d: path("ied1a", "nids", "hmi2"), dur: 3.2, begin: 1.6 },
  { d: path("hmi3", "nids", "ied1b"), dur: 3.6, begin: 0.8 },
  { d: path("ied1b", "nids", "hmi3"), dur: 3.6, begin: 2.6 },
  { d: path("hmi2", "nids", "ied4c"), dur: 3.4, begin: 2.1 },
  { d: path("ied4c", "nids", "hmi2"), dur: 3.4, begin: 3.8 },
];

function NodeMark({ id }: { id: NodeId }) {
  const mark = useMarkSrc();
  const n: Node = NODES[id];
  const core = id === "nids";
  const kind = id === "attacker" ? "bad" : core ? "core" : "";
  const s = core ? 72 : 50;
  return (
    <g className={`net-node ${kind}`} transform={`translate(${n.x - s / 2},${n.y - s / 2})`}>
      <rect width={s} height={s} rx={core ? 20 : 14} />
      {core
        ? <image href={mark} x={12} y={11} width={s - 24} height={s - 22} />
        : n.Icon && <n.Icon x={(s - 22) / 2} y={(s - 22) / 2} width={22} height={22} strokeWidth={1.8} />}
      <text x={s / 2} y={s + 17} textAnchor="middle" className="net-label">{n.label}</text>
      <text x={s / 2} y={s + 31} textAnchor="middle" className="net-sub">{n.ip}</text>
    </g>
  );
}

function NetworkPicture({ animate }: { animate: boolean }) {
  const { nids, attacker } = NODES;
  const attack = path("attacker", "nids");
  return (
    <svg className="net" viewBox="0 0 540 500" role="img"
         aria-label="Substation network from the CIC-Modbus-2023 testbed: two SCADA HMIs poll three IEDs; SafeNIDS watches the traffic and stops packets from the attacker">
      <defs>
        <radialGradient id="core-glow">
          <stop offset="0" stopColor="var(--signal)" stopOpacity=".3" />
          <stop offset="1" stopColor="var(--signal)" stopOpacity="0" />
        </radialGradient>
      </defs>

      <circle cx={nids.x} cy={nids.y} r="130" fill="url(#core-glow)" />
      {animate && [0, 1.5].map((b) => (
        <circle key={b} cx={nids.x} cy={nids.y} r="44" className="radar-ring">
          <animate attributeName="r" values="44;135" dur="3s" begin={`${b}s`} repeatCount="indefinite" />
          <animate attributeName="opacity" values=".55;0" dur="3s" begin={`${b}s`} repeatCount="indefinite" />
        </circle>
      ))}

      {LINKS.map(([a, b]) => (
        <line key={a + b} className="net-link" x1={NODES[a].x} y1={NODES[a].y} x2={NODES[b].x} y2={NODES[b].y} />
      ))}
      <line className="net-link bad" x1={attacker.x} y1={attacker.y} x2={nids.x} y2={nids.y} />

      {animate && BENIGN_FLOWS.map((f, i) => (
        <circle key={i} r="4.5" className="pkt ok" opacity={0}>
          <set attributeName="opacity" to="1" begin={`${f.begin}s`} />
          <animateMotion path={f.d} dur={`${f.dur}s`} begin={`${f.begin}s`} repeatCount="indefinite" />
        </circle>
      ))}

      {animate && (
        <>
          <circle r="5.5" className="pkt bad" opacity={0}>
            <animateMotion path={attack} dur="2.4s" begin="0.6s" repeatCount="indefinite" keyPoints="0;1;1" keyTimes="0;0.7;1" calcMode="linear" />
            <animate attributeName="opacity" values="1;1;0;0" keyTimes="0;0.68;0.72;1" dur="2.4s" begin="0.6s" repeatCount="indefinite" />
          </circle>
          <circle cx={nids.x} cy={nids.y} r="38" className="block-ring">
            <animate attributeName="r" values="38;38;64" keyTimes="0;0.7;1" dur="2.4s" begin="0.6s" repeatCount="indefinite" />
            <animate attributeName="opacity" values="0;0.9;0" keyTimes="0;0.7;1" dur="2.4s" begin="0.6s" repeatCount="indefinite" />
          </circle>
        </>
      )}

      {(Object.keys(NODES) as NodeId[]).map((id) => <NodeMark key={id} id={id} />)}
    </svg>
  );
}

// ---------- live feed card ----------
function LiveFeed({ rows, offline }: { rows: FeedRow[]; offline: boolean }) {
  return (
    <div className="glass feed" aria-live="polite">
      <div className="feed-head"><span className="live-dot" />Detector on real test packets</div>
      {rows.length === 0 ? (
        <div className="faint" style={{ padding: "10px 0" }}>{offline ? "Start the API to see live results." : "Waiting for the first packet."}</div>
      ) : rows.map((r) => {
        const right = r.predicted === r.true_label;
        return (
          <div key={r.key} className="feed-row">
            <span className={`feed-tag ${r.is_attack ? "bad" : "ok"}`}>{r.is_attack ? "Blocked" : "Allowed"}</span>
            <span className="feed-name">{className(r.predicted)}</span>
            <span className="faint num">{pct(r.confidence, 0)}</span>
            <span className={`feed-check ${right ? "ok" : "bad"}`}
                  title={right ? "Matches the true label" : `True label: ${className(r.true_label)}`}
                  aria-label={right ? "Correct" : `Wrong, true label ${className(r.true_label)}`}>
              {right ? <Check size={14} strokeWidth={2.6} /> : <X size={14} strokeWidth={2.6} />}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function Hero({ run, offline, onExplore }: { run?: string; offline: boolean; onExplore: () => void }) {
  const animate = !useReducedMotion();
  const feed = useLiveFeed(run);

  return (
    <section className="hero">
      <div className="hero-grid" aria-hidden />
      <div className="hero-glow" aria-hidden />

      <div className="hero-copy">
        <h1 className="hero-title">Safe<span>NIDS</span></h1>
        <p className="hero-lead">
          An intrusion detector for power-grid substation networks, tested against attackers who shape their
          Modbus packets to slip past it.
        </p>
        <div className="hero-actions">
          <button className="btn btn-lg" onClick={onExplore}>Explore the system<ArrowDown size={17} /></button>
          <a className="btn btn-ghost btn-lg" href="#/overview">Open dashboard</a>
        </div>
      </div>

      <div className="hero-visual">
        <NetworkPicture animate={animate} />
        <LiveFeed rows={feed} offline={offline} />
      </div>
    </section>
  );
}
