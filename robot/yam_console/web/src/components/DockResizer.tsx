import { useCallback, useState, type RefObject } from "react";

/**
 * A dock's width, set by dragging its inner edge and remembered per browser. ``null`` means the default
 * (the CSS clamp in App.tsx), so a dock nobody has dragged keeps following the window.
 */
export function useDockWidth(key: string): [number | null, (w: number | null) => void] {
  const storageKey = `yam-console-dock-${key}`;
  const [width, setWidth] = useState<number | null>(() => {
    try {
      const v = Number(localStorage.getItem(storageKey));
      return Number.isFinite(v) && v > 0 ? v : null;
    } catch {
      return null;
    }
  });
  const set = useCallback(
    (w: number | null) => {
      setWidth(w);
      try {
        if (w === null) localStorage.removeItem(storageKey);
        else localStorage.setItem(storageKey, String(Math.round(w)));
      } catch {
        /* private window: the width just isn't remembered */
      }
    },
    [storageKey],
  );
  return [width, set];
}

const CENTRE_MIN = 420; // the 3D figure never gets narrower than this: the viewport leads

/**
 * The drag handle on a dock's inner edge. It sits over the dock's hairline, 9 px wide to grab, and darkens the
 * hairline on hover and while dragging. Double-click puts the dock back to its default width; arrow keys move it
 * 16 px at a time when focused.
 */
export function DockResizer({
  side,
  dock,
  other,
  min,
  max,
  onChange,
}: {
  side: "left" | "right"; // which dock this handle belongs to: it sits on that dock's inner edge
  dock: RefObject<HTMLElement | null>;
  other: RefObject<HTMLElement | null>;
  min: number;
  max: number;
  onChange: (w: number | null) => void;
}) {
  const [dragging, setDragging] = useState(false);
  const limit = (w: number) => {
    const room = window.innerWidth - (other.current?.getBoundingClientRect().width ?? 0) - CENTRE_MIN;
    return Math.round(Math.max(min, Math.min(w, max, room)));
  };
  const current = () => dock.current?.getBoundingClientRect().width ?? min;

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const startX = e.clientX;
    const startW = current();
    const sign = side === "left" ? 1 : -1;
    const target = e.currentTarget;
    target.setPointerCapture(e.pointerId);
    setDragging(true);
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    const move = (ev: PointerEvent) => onChange(limit(startW + sign * (ev.clientX - startX)));
    const up = () => {
      setDragging(false);
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      target.removeEventListener("pointermove", move);
      target.removeEventListener("pointerup", up);
      target.removeEventListener("pointercancel", up);
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", up);
    target.addEventListener("pointercancel", up);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    const grow = side === "left" ? "ArrowRight" : "ArrowLeft";
    const shrink = side === "left" ? "ArrowLeft" : "ArrowRight";
    if (e.key === grow) onChange(limit(current() + 16));
    else if (e.key === shrink) onChange(limit(current() - 16));
    else if (e.key === "Home") onChange(null);
    else return;
    e.preventDefault();
  };

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={`Resize the ${side} dock (double-click to reset)`}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={Math.round(dock.current?.getBoundingClientRect().width ?? 0)}
      tabIndex={0}
      onPointerDown={onPointerDown}
      onDoubleClick={() => onChange(null)}
      onKeyDown={onKeyDown}
      className={`group absolute inset-y-0 z-20 hidden w-[9px] cursor-col-resize touch-none lg:block ${
        side === "left" ? "-right-[5px]" : "-left-[5px]"
      } focus-visible:outline-none`}
    >
      <span
        className={`absolute inset-y-0 left-1/2 w-px -translate-x-1/2 transition-[background-color,width] duration-150 ${
          dragging ? "w-[2px] bg-ink-3" : "bg-transparent group-hover:bg-line-strong group-focus-visible:w-[2px] group-focus-visible:bg-ink-3"
        }`}
      />
    </div>
  );
}
