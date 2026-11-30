import { useEffect, useRef } from "react";
import { useRollout } from "../lib/rollout";
import { Button } from "./controls";

/**
 * The buttons of whichever Transport is on screen (one at a time: each lives in a left-dock tab), so the replay
 * keys can move focus to the button a key stands for.
 */
const shown: { play: HTMLButtonElement | null; back: HTMLButtonElement | null; next: HTMLButtonElement | null } = {
  play: null,
  back: null,
  next: null,
};

const goTo = (s: number) => {
  const { rollout } = useRollout.getState();
  if (rollout) useRollout.setState({ playing: false, step: Math.max(0, Math.min(rollout.steps - 1, s)) });
};

/**
 * Play / Pause, Back and Next for the loaded rollout: the same in the Policy and Demonstrations tabs. Back and Next step the
 * replay one bridge step (one action): the arm, the chunk, the strips and the timeline all follow.
 */
export function Transport() {
  const step = useRollout((s) => s.step);
  const playing = useRollout((s) => s.playing);
  const steps = useRollout((s) => s.rollout?.steps ?? 0);
  const play = useRef<HTMLButtonElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const next = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    Object.assign(shown, { play: play.current, back: back.current, next: next.current });
    return () => {
      Object.assign(shown, { play: null, back: null, next: null });
    };
  }, []);
  return (
    <div className="flex flex-wrap gap-2">
      <Button ref={play} onClick={() => useRollout.setState({ playing: !playing })} className="w-[84px]" disabled={!steps}>
        {playing ? "Pause" : "Play"}
      </Button>
      <Button ref={back} onClick={() => goTo(step - 1)} disabled={!steps || step === 0}>
        ← Back
      </Button>
      <Button ref={next} onClick={() => goTo(step + 1)} disabled={!steps || step === steps - 1}>
        Next →
      </Button>
    </div>
  );
}

/**
 * Replay keys, while a tab that replays is open (``active``): ← and → step like Back and Next (Shift: 5 steps),
 * Space plays or pauses. Keys typed into a field, or used by a slider or select, are left alone. Each press moves
 * focus to the button it stands for, so its focus ring shows which control the key just used.
 */
export function useReplayKeys(active: boolean) {
  useEffect(() => {
    if (!active) return;
    const ours = (e: KeyboardEvent) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== " ") return false;
      if (e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return false;
      const el = e.target instanceof HTMLElement ? e.target : null;
      if (el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) || el.getAttribute("role") === "separator")) return false;
      return !!useRollout.getState().rollout;
    };
    const onKey = (e: KeyboardEvent) => {
      if (!ours(e)) return;
      e.preventDefault(); // Space would also scroll the page, or click whichever button has focus
      if (e.repeat && e.key === " ") return; // holding Space doesn't flicker play / pause
      const { step, playing } = useRollout.getState();
      if (e.key === " ") {
        useRollout.setState({ playing: !playing });
        shown.play?.focus({ preventScroll: true });
        return;
      }
      goTo(step + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 5 : 1));
      (e.key === "ArrowRight" ? shown.next : shown.back)?.focus({ preventScroll: true });
    };
    // A focused button clicks on Space's keyup: stop that, or Space would toggle twice.
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === " " && ours(e)) e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [active]);
}
