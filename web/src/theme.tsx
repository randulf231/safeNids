import { asset } from "./api";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

export type ThemeName = "light" | "dark";

// Chart colors per mode, from the validated dataviz reference palette.
// SVG attributes can't read CSS variables, so charts take these values directly.
const CHART = {
  light: { accent: "#0067e3", accentRgb: "0,103,227", critical: "#dc3c3d", good: "#0aac23", muted: "#8a97a8", grid: "#e0e7f0", axis: "#66758a", tooltipBg: "#ffffff", tooltipBorder: "#e0e7f0", text: "#0e1c33" },
  dark: { accent: "#3d8bff", accentRgb: "61,139,255", critical: "#ef4b4c", good: "#22c03a", muted: "#7c8ca5", grid: "#1a2d4c", axis: "#7c8ca5", tooltipBg: "#0b1a33", tooltipBorder: "#24395c", text: "#e6edf7" },
};

type Ctx = { theme: ThemeName; toggle: () => void; chart: (typeof CHART)["light"] };
const ThemeContext = createContext<Ctx | null>(null);

function initial(): ThemeName {
  const saved = localStorage.getItem("safenids-theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<ThemeName>(initial);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("safenids-theme", theme);
  }, [theme]);
  const toggle = () => setTheme((t) => (t === "dark" ? "light" : "dark"));
  return <ThemeContext.Provider value={{ theme, toggle, chart: CHART[theme] }}>{children}</ThemeContext.Provider>;
}

export function useTheme(): Ctx {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error("useTheme outside ThemeProvider");
  return ctx;
}

/** Logo mark: the light variant keeps the navy part visible on dark backgrounds. */
export function useMarkSrc(onDark = false): string {
  const { theme } = useTheme();
  return asset(onDark || theme === "dark" ? "/brand/mark-light.png" : "/brand/mark.png");
}
