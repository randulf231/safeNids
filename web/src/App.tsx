import { useEffect, useState, type ReactNode } from "react";
import {
  Database, LayoutDashboard, Menu, Moon, PanelLeftClose, PanelLeftOpen, Radar, ShieldCheck, Sun, Swords, X,
} from "lucide-react";
import { api } from "./api";
import { useAsync } from "./components";
import { AttackLab } from "./pages/AttackLab";
import { Data } from "./pages/Data";
import { Detector } from "./pages/Detector";
import { Landing } from "./pages/Landing";
import { Overview } from "./pages/Overview";
import { Defense } from "./pages/Defense";
import { useMarkSrc, useTheme } from "./theme";

type Route = { path: string; label: string; icon: ReactNode; render: () => ReactNode };

// App pages shown in the sidebar. The landing page ("/") is separate and has no sidebar.
export const ROUTES: Route[] = [
  { path: "/overview", label: "Overview", icon: <LayoutDashboard size={18} />, render: () => <Overview /> },
  { path: "/data", label: "Data", icon: <Database size={18} />, render: () => <Data /> },
  { path: "/detector", label: "Detector", icon: <Radar size={18} />, render: () => <Detector /> },
  { path: "/attack-lab", label: "Attack Lab", icon: <Swords size={18} />, render: () => <AttackLab /> },
  { path: "/defense", label: "Defense", icon: <ShieldCheck size={18} />, render: () => <Defense /> },
];

function useHashRoute(): string {
  const read = () => window.location.hash.replace(/^#/, "") || "/";
  const [path, setPath] = useState(read);
  useEffect(() => {
    const on = () => { setPath(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return path;
}

function useCollapsed() {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("safenids-sidebar") === "collapsed");
  useEffect(() => localStorage.setItem("safenids-sidebar", collapsed ? "collapsed" : "open"), [collapsed]);
  return [collapsed, () => setCollapsed((c) => !c)] as const;
}

function Sidebar({ current, open, collapsed, onClose, onToggleCollapse }: {
  current?: string; open: boolean; collapsed: boolean; onClose: () => void; onToggleCollapse?: () => void;
}) {
  const mark = useMarkSrc();
  return (
    <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Main navigation">
      <div className="brand">
        <a href="#/" className="brand-link" title="SafeNIDS home"><img src={mark} alt="" /><span className="nav-text">SafeNIDS</span></a>
        <button className="icon-btn drawer-close" onClick={onClose} aria-label="Close menu"><X size={18} /></button>
      </div>
      {ROUTES.map((r) => (
        <a key={r.path} href={`#${r.path}`} className={`nav-item ${r.path === current ? "active" : ""}`}
           aria-current={r.path === current ? "page" : undefined} title={collapsed ? r.label : undefined}>
          {r.icon}<span className="nav-text">{r.label}</span>
        </a>
      ))}
      {onToggleCollapse && (
        <button className="nav-item collapse-btn" onClick={onToggleCollapse}
                aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} title={collapsed ? "Expand sidebar" : "Collapse sidebar"}>
          {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}<span className="nav-text">Collapse</span>
        </button>
      )}
    </aside>
  );
}

export function ThemeButton() {
  const { theme, toggle } = useTheme();
  return (
    <button className="icon-btn" onClick={toggle} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
      {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
    </button>
  );
}

export function App() {
  const path = useHashRoute();
  const health = useAsync(api.health, []);
  const [menuOpen, setMenuOpen] = useState(false);
  const [collapsed, toggleCollapsed] = useCollapsed();

  useEffect(() => setMenuOpen(false), [path]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMenuOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const scrim = <div className={`scrim ${menuOpen ? "open" : ""}`} onClick={() => setMenuOpen(false)} />;
  const route = ROUTES.find((r) => r.path === path);

  // Landing page: no dashboard navigation at all; "Open dashboard" is the only way in.
  if (!route) return <Landing apiOffline={!!health.error} />;

  const status = health.loading ? "" : health.data ? "online" : "offline";

  return (
    <div className={`shell ${collapsed ? "collapsed" : ""}`}>
      <Sidebar current={route.path} open={menuOpen} collapsed={collapsed}
               onClose={() => setMenuOpen(false)} onToggleCollapse={toggleCollapsed} />
      {scrim}

      <div className="main">
        <header className="topbar">
          <button className="icon-btn menu-btn" onClick={() => setMenuOpen(true)} aria-label="Open menu" aria-expanded={menuOpen}>
            <Menu size={20} />
          </button>
          <span className="title">{route.label}</span>
          <span className="spacer" />
          <span className={`status ${status}`} title={health.error ?? "Python API"}>
            <span className="dot" /><span className="label">{health.loading ? "Connecting" : health.data ? "API online" : "API offline"}</span>
          </span>
          <ThemeButton />
        </header>
        <main className="content" key={route.path}>{route.render()}</main>
      </div>
    </div>
  );
}
