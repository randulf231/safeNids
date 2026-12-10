import { Fragment, useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { BrainCircuit, Camera, Database, ExternalLink, Menu, ShieldCheck, Swords, X } from "lucide-react";
import { STATIC, api, asset, defaultRun, type RunMetrics, type TeamMember } from "../api";
import { ThemeButton } from "../App";
import { useAsync } from "../components";
import { useMarkSrc } from "../theme";
import { className, compact, int, pct } from "../format";
import { Hero, useReducedMotion } from "./Hero";
import { Tour } from "./Tour";

// Landing page. Every number comes from the API (dataset summary and the latest training run);
// every sentence is backed by the code, the CIC-Modbus-2023 README, or the course guidelines.

const DATASET_URL = "https://www.unb.ca/cic/datasets/modbus-2023.html";

/** Counts up to `value` the first time the element scrolls into view. */
function useCountUp(value: number | undefined, ms = 1100) {
  const ref = useRef<HTMLSpanElement>(null);
  const reduced = useReducedMotion();
  const [shown, setShown] = useState<number | undefined>(undefined);
  useEffect(() => {
    if (value === undefined) return;
    if (reduced) { setShown(value); return; }
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      const t0 = performance.now();
      const step = (t: number) => {
        const k = Math.min(Math.max((t - t0) / ms, 0), 1);
        setShown(value * (1 - Math.pow(1 - k, 3)));
        if (k < 1) raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    }, { threshold: 0.4 });
    io.observe(el);
    return () => { io.disconnect(); cancelAnimationFrame(raf); };
  }, [value, ms, reduced]);
  return [ref, shown] as const;
}

/** Reveal order inside a section: each step waits a little longer (see [data-reveal] in landing.css). */
const order = (i: number) => ({ "--i": i }) as CSSProperties;

function Metric({ value, format, label, note, i = 0 }: {
  value?: number; format: (v: number) => string; label: string; note?: string; i?: number;
}) {
  const [ref, shown] = useCountUp(value);
  return (
    <div className="ln-metric" data-reveal style={order(i)}>
      <span ref={ref} className="ln-metric-value">{shown === undefined ? "–" : format(shown)}</span>
      <span className="ln-metric-label">{label}</span>
      {note && <span className="ln-metric-note">{note}</span>}
    </div>
  );
}

// Each section is a sheet that slides up over the one before it as it scrolls into view.
// Sections are centred, except About ("start"), which reads as running text.
function Section({ id, title, intro, children, align = "center" }: {
  id: string; title: string; intro?: ReactNode; children: ReactNode; align?: "center" | "start";
}) {
  return (
    <section id={id} className={`ln-section ln-sheet ${align === "center" ? "ln-center" : ""}`}>
      <div className="ln-wrap">
        <h2 className="ln-h2" data-reveal style={order(0)}>{title}</h2>
        {intro && <p className="ln-intro" data-reveal style={order(1)}>{intro}</p>}
        {children}
      </div>
    </section>
  );
}

/** Adds "in" to sheets and [data-reveal] elements once they scroll into view (once each). */
function useScrollReveal(root: React.RefObject<HTMLElement | null>, deps: unknown[]) {
  const reduced = useReducedMotion();
  useEffect(() => {
    const el = root.current;
    if (!el || reduced) return;
    el.classList.add("reveal-on");
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          e.target.classList.add("in");
          io.unobserve(e.target);
        }
      }
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.01 });
    el.querySelectorAll(".ln-sheet:not(.in), [data-reveal]:not(.in)").forEach((n) => io.observe(n));
    return () => io.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reduced, ...deps]);
}

// ---------- how it works ----------
type Evasion = { none?: number; noise?: number; adv?: number };

function Steps({ messages, attackMessages, captures, recall, fpr, evasion }: {
  messages?: number; attackMessages?: number; captures?: number; recall?: number; fpr?: number; evasion: Evasion;
}) {
  const normal = messages !== undefined && attackMessages !== undefined ? messages - attackMessages : undefined;
  const defenses = [
    { key: "none", label: "No defense", v: evasion.none },
    { key: "noise", label: "Noise injection", v: evasion.noise },
    { key: "adv", label: "Adversarial training", v: evasion.adv },
  ] as const;
  const top = Math.max(...defenses.map((d) => d.v ?? 0), 1e-9);
  return (
    <ol className="ln-bento">
      <li className="ln-card wide" data-reveal style={order(2)}>
        <div className="ln-card-text">
          <span className="ln-card-num">1</span>
          <h3><Database size={20} />Label real traffic</h3>
          <p>Packet captures from a simulated substation are matched against the attack tools' own logs, so every Modbus message gets a label.</p>
        </div>
        <figure className="ln-card-fig">
          <span className="ln-big">{messages !== undefined ? compact(messages) : "–"}</span>
          <span className="ln-big-label">messages{captures !== undefined ? ` from ${captures} captures` : ""}</span>
          {normal !== undefined && attackMessages !== undefined && (
            <>
              <div className="ln-split" role="img" aria-label={`${compact(normal)} normal and ${compact(attackMessages)} attack messages`}>
                <span className="normal" style={{ flexGrow: normal }} />
                <span className="attack" style={{ flexGrow: attackMessages }} />
              </div>
              <div className="ln-split-key">
                <span><i className="normal" />{compact(normal)} normal</span>
                <span><i className="attack" />{compact(attackMessages)} attack</span>
              </div>
            </>
          )}
        </figure>
      </li>

      <li className="ln-card" data-reveal style={order(3)}>
        <div className="ln-card-text">
          <span className="ln-card-num">2</span>
          <h3><BrainCircuit size={20} />Train the detector</h3>
          <p>A neural network reads 30 features per packet, from Modbus header fields to timing, and names the attack type.</p>
        </div>
        <figure className="ln-card-fig">
          <span className="ln-big good">{recall !== undefined ? pct(recall) : "–"}</span>
          <span className="ln-big-label">of attack packets caught{fpr !== undefined ? `, ${pct(fpr, 2)} false alarms` : ""}</span>
        </figure>
      </li>

      <li className="ln-card" data-reveal style={order(4)}>
        <div className="ln-card-text">
          <span className="ln-card-num">3</span>
          <h3><Swords size={20} />Attack it</h3>
          <p>FGSM and PGD change only what a real attacker could change, such as padding and timing, so every packet stays valid Modbus.</p>
        </div>
        <figure className="ln-card-fig">
          <span className="ln-big bad">{evasion.none !== undefined ? pct(evasion.none) : "–"}</span>
          <span className="ln-big-label">of caught attacks slip past an undefended model at the largest budget</span>
        </figure>
      </li>

      <li className="ln-card wide" data-reveal style={order(5)}>
        <div className="ln-card-text">
          <span className="ln-card-num">4</span>
          <h3><ShieldCheck size={20} />Harden it</h3>
          <p>Adversarial training is compared with no defense and with noise injection, over five runs each.</p>
        </div>
        <figure className="ln-card-fig">
          <div className="ln-bars">
            {defenses.map((d) => (
              <div key={d.key} className={`ln-bar ${d.key}`}>
                <span className="ln-bar-label">{d.label}</span>
                <span className="ln-bar-track"><span style={{ width: `${d.v !== undefined ? Math.max((d.v / top) * 100, 1.5) : 0}%` }} /></span>
                <span className="ln-bar-value">{d.v !== undefined ? pct(d.v) : "–"}</span>
              </div>
            ))}
          </div>
          <figcaption className="ln-big-label">Caught attacks that still evade PGD at the largest budget, mean of five runs</figcaption>
        </figure>
      </li>
    </ol>
  );
}

// ---------- attack types ----------
function AttackTypes({ m }: { m?: RunMetrics }) {
  if (!m) return <div className="ln-attacks-empty faint">Start the API to load per-attack results.</div>;
  const rows = m.per_class.filter((c) => c.label !== "benign").sort((a, b) => b.f1 - a.f1);
  return (
    <div className="ln-attacks">
      {rows.map((c, i) => {
        const tone = c.f1 >= 0.8 ? "good" : c.f1 >= 0.5 ? "mid" : "bad";
        return (
          <div key={c.label} className="ln-attack" data-reveal style={order(i)}>
            <div className="ln-attack-top">
              <span className="ln-attack-name">{className(c.label)}</span>
              <span className={`ln-attack-f1 ${tone}`}>{c.f1.toFixed(2)}</span>
            </div>
            <div className="ln-attack-bar"><span className={tone} style={{ width: `${Math.max(c.f1, 0.015) * 100}%` }} /></div>
            <span className="faint">{int(c.support)} test packets</span>
          </div>
        );
      })}
    </div>
  );
}

// ---------- team ----------
function initials(name: string) {
  const parts = name.split(" ").filter((w) => /^[A-Z]/.test(w));
  return (parts[0]?.[0] ?? "") + (parts[parts.length - 1]?.[0] ?? "");
}

function TeamCard({ m, canEdit, onUploaded }: { m: TeamMember; canEdit: boolean; onUploaded: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pick = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      await api.uploadPhoto(m.id, file);
      onUploaded();
    } catch (e) {
      setError((e as Error).message.replace(/^\d+: /, ""));
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  };
  return (
    <div className="ln-node">
      <div className="ln-node-ring">
        <span className="ln-node-sweep" aria-hidden />
        <div className="ln-avatar">
          {m.photo_version
            ? <img src={STATIC ? asset(`/api-static/team/${m.id}.jpg?v=${m.photo_version}`) : `/api/team/${m.id}/photo?v=${m.photo_version}`} alt={`Photo of ${m.name}`} />
            : <span aria-hidden>{initials(m.name)}</span>}
        </div>
      </div>
      <span className="ln-member-name">{m.name}</span>
      {canEdit && (
        <>
          <button className="ln-upload" onClick={() => input.current?.click()} disabled={busy}>
            <Camera size={15} />{busy ? "Uploading" : m.photo_version ? "Change photo" : "Upload photo"}
          </button>
          <input ref={input} type="file" accept="image/png,image/jpeg,image/webp" hidden
                 onChange={(e) => pick(e.target.files?.[0])} />
        </>
      )}
      {error && <span className="ln-upload-error" role="alert">{error}</span>}
    </div>
  );
}

function Team() {
  const [v, setV] = useState(0);
  const team = useAsync(api.team, [v]);
  if (!team.data) return <p className="faint">{team.error ? "Start the API to load the team." : " "}</p>;
  const members = team.data.members;
  return (
    <div className="ln-crew">
      <div className="ln-crew-row">
        {members.map((m, i) => (
          <Fragment key={m.id}>
            {i > 0 && <span className="ln-crew-link" aria-hidden><i /><i /></span>}
            <TeamCard m={m} canEdit={team.data!.can_edit} onUploaded={() => setV((x) => x + 1)} />
          </Fragment>
        ))}
      </div>
      <p className="ln-crew-note">
        Built and developed SafeNIDS for CIS513/613 Advanced Computer Networks, Department of Computer Information
        Systems, Near East University.
      </p>
    </div>
  );
}

// ---------- page ----------
const SECTIONS = [
  { id: "how", label: "How it works" },
  { id: "results", label: "Results" },
  { id: "screens", label: "Screens" },
  { id: "about", label: "About" },
  { id: "team", label: "Team" },
];

/** Plain-language reason each hard attack type is hard; shown next to its measured score. */
const LIMIT_REASON: Record<string, string> = {
  false_data_injection:
    "The packet is a perfectly normal reply from the right device; only the number inside it is false. The detector does not read register values yet, so it cannot tell. Reading values is the next step.",
  delay_response:
    "The reply is genuine, just sent late. With only a handful of test packets, one miss moves the score a lot.",
  replay:
    "A replayed command is an exact copy of a real one sent earlier. The only clue is when it arrives and its transaction number, so some copies pass as normal.",
};

export function Landing({ apiOffline }: { apiOffline: boolean }) {
  const [menuOpen, setMenuOpen] = useState(false);
  const data = useAsync(api.data, []);
  const runs = useAsync(api.runs, []);
  const latest = defaultRun(runs.data);
  const metrics = useAsync(() => (latest ? api.run(latest.name) : Promise.resolve(undefined)), [latest?.name]);
  const defense = useAsync(api.defense, []);
  const def = defense.data?.defenses;
  const lastPgd = (k: "none" | "noise" | "adv") => {
    const rows = def?.[k]?.attack.pgd;
    return rows?.length ? rows[rows.length - 1].evasion_rate.mean ?? undefined : undefined;
  };
  const m = metrics.data;
  const d = data.data;
  const weakest = m ? m.per_class.filter((c) => c.label !== "benign").sort((a, b) => a.f1 - b.f1).slice(0, 3) : [];

  const pageRef = useRef<HTMLDivElement>(null);
  useScrollReveal(pageRef, [m, d]);
  const mark = useMarkSrc();
  const markOnDark = useMarkSrc(true);
  const go = (id: string) => {
    setMenuOpen(false);
    requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" }));
  };
  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMenuOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [menuOpen]);

  return (
    <div className="landing" ref={pageRef}>
      <header className={`ln-top ${menuOpen ? "menu-open" : ""}`}>
        <div className="ln-top-inner">
          <a href="#/" className="ln-logo" aria-label="SafeNIDS home"><img src={mark} alt="" />SafeNIDS</a>
          <nav className="ln-links" aria-label="Page sections">
            {SECTIONS.map((x) => <button key={x.id} onClick={() => go(x.id)}>{x.label}</button>)}
          </nav>
          <span className="spacer" />
          <ThemeButton />
          <button className="icon-btn ln-burger" onClick={() => setMenuOpen((o) => !o)}
                  aria-label={menuOpen ? "Close menu" : "Open menu"} aria-expanded={menuOpen} aria-controls="ln-menu">
            <span className="ln-burger-icon" key={menuOpen ? "x" : "menu"}>
              {menuOpen ? <X size={22} /> : <Menu size={22} />}
            </span>
          </button>
        </div>
        {/* Always mounted and laid over the page, so opening it animates and never pushes content down. */}
        <nav id="ln-menu" className={`ln-menu ${menuOpen ? "open" : ""}`} aria-label="Page sections"
             aria-hidden={!menuOpen} inert={!menuOpen}>
          {SECTIONS.map((x, i) => (
            <button key={x.id} onClick={() => go(x.id)} style={{ "--i": i } as CSSProperties}>{x.label}</button>
          ))}
        </nav>
      </header>
      <div className={`ln-menu-scrim ${menuOpen ? "open" : ""}`} onClick={() => setMenuOpen(false)} aria-hidden />

      <div className="ln-wrap ln-hero-wrap">
        <Hero run={latest?.name} offline={apiOffline} onExplore={() => go("how")} />
      </div>

      <Section id="how" title="How SafeNIDS works"
               intro="Four steps, from raw packet captures to a detector that still works when attackers fight back.">
        <Steps messages={d?.messages} attackMessages={d?.attack_messages} captures={d?.captures} recall={m?.detection.recall}
               fpr={m?.detection.false_positive_rate} evasion={{ none: lastPgd("none"), noise: lastPgd("noise"), adv: lastPgd("adv") }} />
      </Section>

      <Section id="results" title="What the detector does today"
               intro={<>Measured on held-out test traffic that comes later in time than anything the model trained on{latest ? <> (run <code>{latest.name}</code>)</> : null}.</>}>
        <div className="ln-metrics">
          <Metric value={d?.messages} format={(v) => compact(v)} label="Modbus messages labeled" i={2} note={d ? `${d.captures} captures` : undefined} />
          <Metric value={d?.attack_messages} format={(v) => compact(v)} label="of them are attacks" i={3} />
          <Metric value={m?.detection.recall} format={(v) => pct(v)} label="attack packets caught" i={4} />
          <Metric value={m?.detection.false_positive_rate} format={(v) => pct(v, 2)} label="false alarms on normal traffic" i={5} />
          <Metric value={m?.cost.latency_ms_single} format={(v) => `${v.toFixed(2)} ms`} label="to check one packet" i={6} note={m ? `CPU, ${m.cost.cpu_threads} threads` : undefined} />
          <Metric value={m ? m.cost.throughput_kpps_batched * 1000 : undefined} format={(v) => compact(v)} label="packets per second in batches" i={7} />
        </div>

        <h3 className="ln-h3" data-reveal>Each of the nine attack types</h3>
        <p className="ln-sub" data-reveal>F1 score per attack type on the test split: 1.00 is perfect. Sorted best to worst.</p>
        <AttackTypes m={m} />

        {weakest.length > 0 && (
          <div className="ln-honest" data-reveal>
            <h3>Known limits, and why</h3>
            <p>
              Three attack types score lowest. Each has a clear reason, and none is a bug: they are attacks that
              look exactly like normal traffic to a detector that reads one packet's shape and timing.
            </p>
            <ul className="ln-limits">
              {weakest.map((c) => (
                <li key={c.label}>
                  <b>{className(c.label)}</b> <span className="faint">F1 {c.f1.toFixed(2)}, {c.support} test packets</span>
                  <span>{LIMIT_REASON[c.label] ?? "Few test packets, so the score moves a lot from run to run."}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </Section>

      <Section id="screens" title="Inside the app"
               intro="A guided tour of the running system. Every chart is drawn from the real labeled data and the trained models.">
        <div data-reveal style={order(2)}><Tour /></div>
      </Section>

      <Section id="about" title="About SafeNIDS" align="start">
        <div className="ln-about" data-reveal style={order(1)}>
          <div className="ln-about-text">
            <p>
              Substations use Modbus/TCP to let control software read and write values on field devices. The
              protocol has no authentication, so any host that reaches the network can send commands that look
              legitimate. Deep-learning detectors can spot this traffic with very high accuracy, but an attacker who
              knows a detector is there can shape packets to avoid it.
            </p>
            <p>
              SafeNIDS measures how far that goes. We build a detector from real captures, attack it with
              adversarial packets that stay valid Modbus, and test whether adversarial training makes it hold up.
              Results are reported against recent published work, with the spread over five runs.
            </p>
            <p>
              The data is the <a href={DATASET_URL} target="_blank" rel="noreferrer">CIC-Modbus-2023 dataset<ExternalLink size={13} /></a> from
              the Canadian Institute for Cybersecurity, University of New Brunswick. It was recorded on a simulated
              substation of SCADA HMIs and IEDs, with attacks from an external host, a compromised HMI and a
              compromised IED.
            </p>
          </div>
          <dl className="ln-facts">
            <div><dt>Course</dt><dd>CIS513/613 Advanced Computer Networks</dd></div>
            <div><dt>Group</dt><dd>G_C</dd></div>
            <div><dt>Built with</dt><dd>Python, PyTorch, scikit-learn, FastAPI, React, TypeScript</dd></div>
            <div><dt>Attacks and defense</dt><dd>FGSM and PGD written in PyTorch, adversarial training</dd></div>
          </dl>
        </div>
      </Section>

      <Section id="team" title="The team">
        <div data-reveal style={order(2)}><Team /></div>
      </Section>

      <footer className="ln-footer ln-sheet">
        <div className="ln-wrap ln-footer-grid">
          <div className="ln-footer-brand">
            <a href="#/" className="ln-logo"><img src={markOnDark} alt="" />SafeNIDS</a>
            <p>An intrusion detector for Modbus/TCP substation networks, and a study of how well it resists adversarial packets.</p>
            <a className="ln-footer-cta" href="#/overview">Open dashboard</a>
          </div>
          <nav aria-label="This page">
            <h4>Project</h4>
            {SECTIONS.map((x) => <button key={x.id} onClick={() => go(x.id)}>{x.label}</button>)}
          </nav>
          <nav aria-label="Sources">
            <h4>Sources</h4>
            <a href={DATASET_URL} target="_blank" rel="noreferrer">CIC-Modbus-2023 dataset</a>
            <a href="http://localhost:8000/docs" target="_blank" rel="noreferrer">API reference</a>
          </nav>
        </div>
        <div className="ln-wrap ln-footer-bottom">
          <span>© 2026 SafeNIDS. All rights reserved.</span>
          <span>Built and developed by Matthew Oluwabusayo Opoola and Randulf Koko Yancy Jr for CIS513/613 Advanced Computer Networks.</span>
        </div>
      </footer>
    </div>
  );
}
