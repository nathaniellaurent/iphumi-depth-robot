import { Note, Section, Select } from "../components/controls";
import { useStore } from "../lib/store";

function CodeBlock({ children }: { children: string }) {
  return (
    <pre className="overflow-x-auto rounded-[var(--radius-control)] bg-field px-3.5 py-3 font-mono text-[12px] leading-[1.55] text-ink">
      {children}
    </pre>
  );
}

export function CodePanel() {
  const { code, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!code || !settings) return null;
  return (
    <div className="px-6 pb-8">
      <Section title="The same calls in i2rt" note="current values">
        {settings.explain && (
          <Note>
            Every number in the other tabs comes from the functions in yam_console/kinematics_core.py. Their docstrings carry
            the math.
          </Note>
        )}
        <CodeBlock>{code.live}</CodeBlock>
        <p className="mt-1.5 text-[12.5px] text-ink-3">With the gripper model loaded, i2rt's q has two finger entries after these six.</p>
      </Section>
      <Section title="Source">
        <Select
          label="Function"
          value={settings.code}
          options={code.functions.map((f) => ({ value: f, label: f }))}
          onChange={(v) => send({ type: "set", key: "code", value: v })}
          className="min-w-0 flex-1"
        />
        <div className="mt-3">
          <CodeBlock>{code.source}</CodeBlock>
        </div>
      </Section>
    </div>
  );
}
