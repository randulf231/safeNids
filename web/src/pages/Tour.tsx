import { asset } from "../api";
import { useEffect, useRef, useState } from "react";
import { api, defaultRun } from "../api";
import { useAsync } from "../components";
import { useReducedMotion } from "./Hero";

// A guided tour of the dashboard: real screenshots of each page (1440 x 900) with a cursor that
// shows how each page is used. Positions are in screenshot pixels, measured from the running app.
// Dropdown menus are drawn over the screenshot from the same data the page's own <select> uses.

const W = 1440;
const H = 900;

type Menu = { left: number; top: number; width: number; items: string[]; selected: string; delayed?: boolean };
type Step = { x: number; y: number; say: string; click?: boolean; menu?: Menu };
type Screen = { key: string; label: string; src: string; alt: string; steps: Step[] };

const SIDEBAR = { data: [82, 132], detector: [82, 175], attack: [82, 218], defense: [82, 260] } as const;
const ROW = 26; // height of one menu row, in screenshot pixels

function screens(runs: string[], selectedRun: string, budgets: string[], selectedBudget: string): Screen[] {
  const runMenu: Menu = { left: 1269, top: 112, width: 150, items: runs, selected: selectedRun };
  const budgetMenu: Menu = { left: 1253, top: 376, width: 130, items: budgets, selected: selectedBudget };
  const itemY = (m: Menu) => m.top + 6 + ROW * Math.max(m.items.indexOf(m.selected), 0) + ROW / 2;
  return [
    {
      key: "overview", label: "Overview", src: asset("/screens/tour/overview.png"),
      alt: "Overview page with links to the four stages and headline results",
      steps: [
        { x: 693, y: 228, say: "Each card opens one stage of the project." },
        { x: 982, y: 372, say: "Headline results of the baseline detector, from the test split." },
        { x: 404, y: 228, say: "Open a stage, starting with the data.", click: true },
      ],
    },
    {
      key: "data", label: "Data", src: asset("/screens/tour/data.png"),
      alt: "Data page: attacks by type, packets per scenario and the time-ordered split",
      steps: [
        { x: 600, y: 316, say: "Attack messages by type, on a log scale." },
        { x: 1010, y: 484, say: "Normal and attack traffic in each recorded scenario." },
        { x: 905, y: 709, say: "Messages per class in the train, validation and test sets, split by time." },
        { x: SIDEBAR.detector[0], y: SIDEBAR.detector[1], say: "Next, the detector.", click: true },
      ],
    },
    {
      key: "detector", label: "Detector", src: asset("/screens/tour/detector.png"),
      alt: "Detector page: per-class F1, confusion matrix, training curve and cost",
      steps: [
        { x: 1330, y: 93, say: "Choose which trained model to inspect.", click: true, menu: { ...runMenu, delayed: true } },
        { x: 1325, y: itemY(runMenu), say: "Every number on the page updates to that model.", click: true, menu: runMenu },
        { x: 1027, y: 512, say: "The confusion matrix: false data injection is read as normal traffic." },
        { x: 470, y: 586, say: "F1 for each attack type, weakest at the bottom." },
        { x: SIDEBAR.attack[0], y: SIDEBAR.attack[1], say: "Now attack it.", click: true },
      ],
    },
    {
      key: "attack-lab", label: "Attack Lab", src: asset("/screens/tour/attack-lab.png"),
      alt: "Attack Lab page: evasion against perturbation budget and evasion per attack type",
      steps: [
        { x: 1312, y: 357, say: "Choose how far the attacker may move each packet.", click: true, menu: { ...budgetMenu, delayed: true } },
        { x: 1305, y: itemY(budgetMenu), say: "The per-attack evasion updates for that budget.", click: true, menu: budgetMenu },
        { x: 1091, y: 397, say: "Share of caught attacks of each type that slip past as normal." },
        { x: 787, y: 549, say: "Evasion grows with the budget, for FGSM and PGD." },
        { x: SIDEBAR.defense[0], y: SIDEBAR.defense[1], say: "Then defend.", click: true },
      ],
    },
    {
      key: "defense", label: "Defense", src: asset("/screens/tour/defense.png"),
      alt: "Defense page: evasion per defense across budgets, per attack, mean of five runs",
      steps: [
        { x: 787, y: 418, say: "Without a defense, evasion climbs fastest as the budget grows." },
        { x: 787, y: 614, say: "Adversarial training stays close to zero at every budget." },
        { x: 1091, y: 709, say: "Evasion per attack and defense, mean and spread over five runs." },
        { x: 1210, y: 290, say: "The same result in one number per defense." },
      ],
    },
  ];
}

const STEP_MS = 2600;

export function Tour() {
  const reduced = useReducedMotion();
  const runs = useAsync(api.runs, []);
  const base = defaultRun(runs.data);
  const attacks = useAsync(() => (base ? api.attacks(base.name) : Promise.resolve(undefined)), [base?.name]);
  const eps = attacks.data?.epsilons ?? [];
  const list = screens(
    (runs.data ?? []).map((r) => r.name), base?.name ?? "",
    eps.map((e) => `budget ${e}`), eps.length ? `budget ${eps[eps.length - 1]}` : "",
  );

  const [pos, setPos] = useState({ screen: 0, step: 0 });
  const [visible, setVisible] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const s = list[pos.screen];
  const step = s.steps[pos.step];

  useEffect(() => {
    const el = root.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting), { threshold: 0.35 });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (reduced || !visible) return;
    const t = setTimeout(() => setPos(({ screen, step }) =>
      step + 1 < list[screen].steps.length ? { screen, step: step + 1 } : { screen: (screen + 1) % list.length, step: 0 }), STEP_MS);
    return () => clearTimeout(t);
  }, [pos, visible, reduced, list.length]); // eslint-disable-line react-hooks/exhaustive-deps

  const menu = step.menu && step.menu.items.length > 0 ? step.menu : undefined;
  const pctX = (v: number) => `${(v / W) * 100}%`;
  const pctY = (v: number) => `${(v / H) * 100}%`;

  return (
    <div className="tour" ref={root}>
      <div className="ln-tabs" role="tablist" aria-label="App screens">
        {list.map((x, i) => (
          <button key={x.key} role="tab" aria-selected={i === pos.screen} className={`ln-tab ${i === pos.screen ? "active" : ""}`}
                  onClick={() => setPos({ screen: i, step: 0 })}>
            {x.label}
            {i === pos.screen && !reduced && (
              <span className="tour-progress" aria-hidden>
                <span style={{ width: `${((pos.step + 1) / x.steps.length) * 100}%` }} />
              </span>
            )}
          </button>
        ))}
      </div>
      <figure className="ln-frame tour-frame">
        <div className="ln-frame-bar" aria-hidden>
          <span className="mac-lights"><i className="mac-close" /><i className="mac-min" /><i className="mac-max" /></span>
          <span className="mac-title">SafeNIDS — {s.label}</span>
        </div>
        <div className="tour-stage">
          {list.map((x, i) => (
            <img key={x.key} src={x.src} alt={i === pos.screen ? x.alt : ""} aria-hidden={i !== pos.screen}
                 className={i === pos.screen ? "on" : ""} loading="lazy" width={W} height={H} />
          ))}
          {menu && (
            <div key={`${pos.screen}-menu`} className={`tour-menu ${menu.delayed ? "delayed" : ""}`} aria-hidden
                 style={{ left: pctX(menu.left), top: pctY(menu.top), width: pctX(menu.width) }}>
              {menu.items.map((it) => <span key={it} className={it === menu.selected ? "sel" : ""}>{it}</span>)}
            </div>
          )}
          {!reduced && (
            <span className="tour-cursor" aria-hidden style={{ left: pctX(step.x), top: pctY(step.y) }}>
              {step.click && <span key={`${pos.screen}-${pos.step}`} className="tour-click" />}
              <svg viewBox="0 0 24 24" key={`c-${pos.screen}-${pos.step}`} className={step.click ? "press" : ""}>
                <path d="M4 2.5 19.5 13l-7 1.2 4 7.3-3 1.6-4-7.4L4 20.5z" />
              </svg>
            </span>
          )}
        </div>
      </figure>
      <p className="ln-caption tour-say">{reduced ? s.alt : step.say}</p>
    </div>
  );
}
