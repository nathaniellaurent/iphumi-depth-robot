import { useStore } from "../lib/store";
import type { PolicyLimit } from "../lib/types";

export const TITLE: Record<PolicyLimit["kind"], string> = { table: "Table limit", reach: "Reach limit", ik: "IK limit" };

/** The limit a running policy is being held by, if any: what the status bar's pill and the banner both read. */
export function usePolicyLimit(): { limit: PolicyLimit; title: string; fault: boolean } | null {
  const limit = useStore((s) => s.view.policy?.limit);
  if (!limit) return null;
  // The table is the one a crash is behind: red. Reach and IK mean the policy asked for something the arm won't do.
  return { limit, title: TITLE[limit.kind] ?? "Limit", fault: limit.kind === "table" };
}

/**
 * A banner under the status bar, on every tab, while a policy's chunks are being cut short by a limit (and for a
 * few seconds after): which limit, at which action of the chunk, and that the arm is holding.
 */
export function PolicyLimitBanner() {
  const hit = usePolicyLimit();
  if (!hit) return null;
  const { limit, title, fault } = hit;
  return (
    <div
      role="alert"
      className={`flex shrink-0 items-baseline gap-2.5 border-b px-6 py-2.5 text-[14px] ${
        fault ? "border-fault text-fault" : "border-line bg-warn-tint text-warn-ink"
      }`}
    >
      <span className={`h-2 w-2 shrink-0 translate-y-[-1px] rounded-full ${fault ? "bg-fault" : "bg-warn"}`} />
      <span className="shrink-0 font-semibold whitespace-nowrap">{title} reached</span>
      <span className={fault ? "text-ink" : ""}>{limit.text.replace(/^[A-Za-z ]+ limit: /, "")}</span>
    </div>
  );
}
