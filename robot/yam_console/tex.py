"""LaTeX in the console's HTML panels, typeset by KaTeX in the browser.

viser draws ``gui.add_html`` content with React's ``dangerouslySetInnerHTML``, so a ``<script>`` inside
it never runs. viser does run ``RunJavascriptMessage`` (that is how it loads Plotly), and replays it to
every client that connects later. ``install`` sends one such message that loads KaTeX from jsDelivr and
watches the page: any element ``<span class="g-tex" data-tex="...">`` is typeset as soon as it appears,
including every time a panel's HTML is replaced.

Without the network the source shows as plain monospace TeX, so nothing is lost, it just isn't pretty.

The panels write math three ways:
  ``inline(src)``   one formula inside prose
  ``md(text)``      prose with ``$...$`` formulas in it
  ``display(src)``  a formula on its own line (``panels._eq``)
  ``matrix(...)``   a numeric matrix, optionally with row and column labels and a heat map
"""

from __future__ import annotations

import html
import re
from typing import Optional, Sequence

import numpy as np

KATEX_VERSION = "0.16.11"

_BOOT_JS = """
(function () {
  if (window.__gTex) return;
  window.__gTex = true;
  var base = "https://cdn.jsdelivr.net/npm/katex@%(v)s/dist/";
  var css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = base + "katex.min.css";
  document.head.appendChild(css);
  // trust: \\htmlStyle paints the heat-map cells. The TeX comes only from this console's own server.
  var opts = { throwOnError: false, trust: true, strict: "ignore", output: "html" };
  function typeset() {
    var els = document.querySelectorAll(".g-tex:not([data-done])");
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      el.setAttribute("data-done", "");
      try {
        katex.render(el.getAttribute("data-tex"), el,
                     Object.assign({ displayMode: el.classList.contains("d") }, opts));
      } catch (e) { console.warn("g-tex", e); }
    }
  }
  var js = document.createElement("script");
  js.src = base + "katex.min.js";
  js.async = true;
  js.onload = function () {
    typeset();
    // Mutation callbacks run before the next paint, so replaced panels never flash raw TeX.
    new MutationObserver(typeset).observe(document.body, { childList: true, subtree: true });
  };
  js.onerror = function () { console.warn("KaTeX did not load; math stays as TeX source."); };
  document.head.appendChild(js);
})();
""" % {"v": KATEX_VERSION}


def install(server) -> None:
    """Load KaTeX into every client of ``server``, now and on later connections. Call once."""
    from viser import _messages

    server.gui._websock_interface.queue_message(_messages.RunJavascriptMessage(source=_BOOT_JS))


# ------------------------------------------------------------------ markup


def inline(src: str) -> str:
    return f'<span class="g-tex" data-tex="{html.escape(src)}">{html.escape(src)}</span>'


def display(src: str) -> str:
    return f'<span class="g-tex d" data-tex="{html.escape(src)}">{html.escape(src)}</span>'


_DOLLARS = re.compile(r"\$([^$]+)\$")


def md(text: str) -> str:
    """Typeset each ``$...$`` in ``text``. Only for text written here: external strings may hold a ``$``."""
    return _DOLLARS.sub(lambda m: inline(m.group(1)), text)


# ---------------------------------------------------------------- matrices


def num(fmt: str, v: float) -> str:
    """Format a number, never showing a negative zero such as -0.00."""
    text = fmt.format(v)
    return fmt.format(0.0) if float(text) == 0.0 else text


def sci(v: float, digits: int = 2) -> str:
    """``1.23 \\times 10^{-4}`` rather than ``1.23e-04``."""
    mantissa, exponent = f"{v:.{digits}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def matrix(
    M: np.ndarray,
    rows: Optional[Sequence[str]] = None,
    cols: Optional[Sequence[str]] = None,
    fmt: str = "{:+.3f}",
    heat: Optional[tuple] = None,
    lhs: Optional[str] = None,
    split: bool = False,
) -> str:
    """TeX for a bracketed numeric matrix.

    ``rows`` / ``cols``: TeX labels set beside and above the brackets, lined up with the entries.
    ``heat``: ``(pos_rgb, neg_rgb)`` strings such as ``"138,164,255"``; each entry gets a tint whose
    strength is its size relative to the largest. ``lhs``: a name, giving ``lhs = [...]`` (no labels).
    ``split``: draw a homogeneous transform as ``[R | p ; 0 | 1]``.
    """
    M = np.atleast_2d(M)
    scale = max(float(np.abs(M).max()), 1e-12)
    text = [[num(fmt, v) for v in row] for row in M]
    widest = [max(col, key=len) for col in zip(*text)]

    def cell(v: float, s: str) -> str:
        if heat is None or abs(v) <= 1e-9:
            return s
        tint = heat[0] if v > 0 else heat[1]
        a = 0.38 * min(abs(v) / scale, 1.0)
        # Padding with an equal negative margin widens the tint without moving the column.
        return rf"\htmlStyle{{background:rgba({tint},{a:.2f});border-radius:2px;padding:1px 3px;margin:0 -3px}}{{{s}}}"

    body_rows = [" & ".join(cell(v, s) for v, s in zip(row, srow)) for row, srow in zip(M, text)]
    if split and M.shape == (4, 4):
        body = (r"\left[\begin{array}{rrr|r}" + r" \\ ".join(body_rows[:3]) + r" \\ \hline "
                + body_rows[3] + r"\end{array}\right]")
    else:
        body = r"\begin{bmatrix*}[r]" + r" \\ ".join(body_rows) + r"\end{bmatrix*}"

    if rows is None and cols is None:
        return f"{lhs} = {body}" if lhs else body

    # Labels: same environment and column widths as the body, so they line up with its entries.
    top = ""
    if cols is not None:
        head = " & ".join(rf"\hphantom{{{w}}}\mathllap{{{c}}}" for w, c in zip(widest, cols))
        top = (" & " if rows is not None else "") + r"\begin{matrix*}[r]" + head + r"\end{matrix*} \\ "
    left = ""
    if rows is not None:
        left = r"\begin{matrix*}[r]" + r" \\ ".join(rows) + r"\end{matrix*} & "
    # Outer ``matrix``: centred cells and no outer padding, so the header sits square over the brackets.
    return r"\begin{matrix}" + top + left + body + r"\end{matrix}"
