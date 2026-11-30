/** Fixed decimals, a sign on signed values, never "-0.00", and a real minus sign. */
export function num(v: number, digits: number, signed = true): string {
  let text = v.toFixed(digits);
  if (Number(text) === 0) text = (0).toFixed(digits);
  if (signed && Number(text) >= 0) text = "+" + text;
  return text.replace("-", "−");
}

/** The same, for TeX: ASCII minus (KaTeX draws its own), and a sign on signed values. */
export function texNum(v: number, digits: number, signed = true): string {
  let text = v.toFixed(digits);
  if (Number(text) === 0) text = (0).toFixed(digits);
  return signed && Number(text) >= 0 ? "+" + text : text;
}

