import { useEffect, useState } from "react";
import * as THREE from "three";

export type ThemeMode = "system" | "light" | "dark";
const KEY = "yam-console-theme";

function systemDark(): boolean {
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function apply(mode: ThemeMode) {
  const dark = mode === "dark" || (mode === "system" && systemDark());
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}

/** Light / dark / follow the OS, remembered per browser. Sets ``data-theme`` on <html>. */
export function useThemeMode(): [ThemeMode, (m: ThemeMode) => void] {
  const [mode, setMode] = useState<ThemeMode>(() => {
    try {
      return (localStorage.getItem(KEY) as ThemeMode) || "system";
    } catch {
      return "system";
    }
  });
  useEffect(() => {
    apply(mode);
    try {
      localStorage.setItem(KEY, mode);
    } catch {
      /* private window: the choice just isn't remembered */
    }
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => mode === "system" && apply(mode);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [mode]);
  return [mode, setMode];
}

const probe = typeof document !== "undefined" ? document.createElement("canvas").getContext("2d") : null;

/** A CSS colour (oklch, var(), anything the browser accepts) as a three.js Color plus its alpha. */
export function cssColor(css: string): { color: THREE.Color; alpha: number } {
  const resolved = css.startsWith("var(")
    ? getComputedStyle(document.documentElement).getPropertyValue(css.slice(4, -1)).trim()
    : css;
  if (!probe) return { color: new THREE.Color(0x888888), alpha: 1 };
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = resolved;
  probe.fillRect(0, 0, 1, 1);
  const [r, g, b, a] = probe.getImageData(0, 0, 1, 1).data;
  return { color: new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace), alpha: a / 255 };
}

/** Re-render when the theme (``data-theme``) changes, so 3D colours read from CSS follow it. */
export function useThemeVersion(): number {
  const [v, setV] = useState(0);
  useEffect(() => {
    const obs = new MutationObserver(() => setV((x) => x + 1));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);
  return v;
}
