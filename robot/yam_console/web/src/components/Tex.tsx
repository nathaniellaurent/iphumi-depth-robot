import katex from "katex";
import "katex/dist/katex.min.css";
import { memo, useMemo } from "react";
import { texNum } from "../lib/format";
import type { Mat } from "../lib/types";

// trust: \htmlStyle paints joint labels and heat cells with the theme's CSS variables. The TeX is ours.
const OPTIONS = { throwOnError: false, trust: true, strict: "ignore" as const, output: "html" as const };

/** One formula. ``display`` puts it on its own line, left-aligned. */
export const Tex = memo(function Tex({ src, display = false }: { src: string; display?: boolean }) {
  const html = useMemo(() => katex.renderToString(src, { ...OPTIONS, displayMode: display }), [src, display]);
  return display ? (
    <div className="tex-display overflow-x-auto" dangerouslySetInnerHTML={{ __html: html }} />
  ) : (
    <span dangerouslySetInnerHTML={{ __html: html }} />
  );
});

/** Prose with $...$ formulas in it. */
export function Md({ text }: { text: string }) {
  const parts = text.split(/\$([^$]+)\$/);
  return (
    <>
      {parts.map((p, i) => (i % 2 ? <Tex key={i} src={p} /> : <span key={i}>{p}</span>))}
    </>
  );
}

/** A joint's column or row label in a matrix. Joints are named, not coloured (DESIGN.md). */
export const jointLabel = (i: number) => `\\textsf{J${i + 1}}`;

export interface MatrixOptions {
  rows?: string[]; // TeX labels beside the brackets
  cols?: string[]; // TeX labels above, lined up with the entries
  digits?: number;
  heat?: boolean; // tint entries by sign and size
  lhs?: string; // "lhs = [...]" (no labels)
  split?: boolean; // a 4×4 transform as [R | p ; 0 | 1]
}

/** TeX for a bracketed numeric matrix (the same layout as the viser console's tex.matrix). */
export function matrixTex(M: Mat, o: MatrixOptions = {}): string {
  const digits = o.digits ?? 3;
  const text = M.map((row) => row.map((v) => texNum(v, digits)));
  const scale = Math.max(1e-12, ...M.flat().map(Math.abs));
  const widest = text[0].map((_, j) => text.map((r) => r[j]).reduce((a, b) => (b.length > a.length ? b : a)));
  // Heat: ink, stronger for larger magnitudes, in five steps (--heat-1..5 in theme.css; no "%" may appear in
  // TeX, where it starts a comment). The sign is already in the number, and red is kept for faults.
  const cell = (v: number, s: string) => {
    if (!o.heat || Math.abs(v) <= 1e-9) return s;
    const step = Math.max(1, Math.ceil(5 * Math.min(Math.abs(v) / scale, 1)));
    return `\\htmlStyle{background:var(--heat-${step});border-radius:2px;padding:1px 3px;margin:0 -3px}{${s}}`;
  };
  const rows = M.map((row, i) => row.map((v, j) => cell(v, text[i][j])).join(" & "));
  const body =
    o.split && M.length === 4 && M[0].length === 4
      ? `\\left[\\begin{array}{rrr|r}${rows.slice(0, 3).join(" \\\\ ")} \\\\ \\hline ${rows[3]}\\end{array}\\right]`
      : `\\begin{bmatrix*}[r]${rows.join(" \\\\ ")}\\end{bmatrix*}`;
  if (!o.rows && !o.cols) return o.lhs ? `${o.lhs} = ${body}` : body;
  let top = "";
  if (o.cols) {
    const head = o.cols.map((c, j) => `\\hphantom{${widest[j]}}\\mathllap{${c}}`).join(" & ");
    top = (o.rows ? " & " : "") + `\\begin{matrix*}[r]${head}\\end{matrix*} \\\\ `;
  }
  const left = o.rows ? `\\begin{matrix*}[r]${o.rows.join(" \\\\ ")}\\end{matrix*} & ` : "";
  return `\\begin{matrix}${top}${left}${body}\\end{matrix}`;
}

/** ``compact``: a smaller face for wide (six-column) matrices, so they fit the dock without scrolling. */
export function Matrix({ M, compact = false, ...o }: { M: Mat; compact?: boolean } & MatrixOptions) {
  return (
    <div className={`overflow-x-auto py-1 ${compact ? "text-[11.5px]" : ""}`}>
      <Tex src={matrixTex(M, o)} display />
    </div>
  );
}
