r"""Render a Markdown file with LaTeX math to one HTML page: $...$ and $`...`$ inline, $$...$$ and ```math fences displayed,
the four forms GitHub renders.

The page loads marked and MathJax from jsDelivr, so it needs a network connection to display. Math is set aside before the
Markdown is parsed, so underscores and backslashes inside it reach MathJax unchanged. The line at the top of the page reports how
many equations were typeset and how many MathJax could not parse.

Run:  .venv\Scripts\python scripts/render_math.py [docs/MATH.md] [--out docs/MATH.html]
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --fg: #1f2328; --bg: #ffffff; --line: #d0d7de; --code: #f6f8fa; --muted: #57606a; --bad: #cf222e; }
@media (prefers-color-scheme: dark) { :root { --fg: #e6edf3; --bg: #0d1117; --line: #30363d; --code: #161b22; --muted: #8d96a0; } }
body { max-width: 1000px; margin: 0 auto; padding: 16px; font: 16px/1.55 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
       color: var(--fg); background: var(--bg); }
table { border-collapse: collapse; display: block; overflow-x: auto; margin: 12px 0; }
th, td { border: 1px solid var(--line); padding: 4px 8px; vertical-align: top; }
code { background: var(--code); padding: 1px 4px; border-radius: 4px; font-size: 90%; }
pre { background: var(--code); padding: 12px; overflow-x: auto; }
.dm { overflow-x: auto; overflow-y: hidden; }
#status { font-size: 13px; color: var(--muted); border-bottom: 1px solid var(--line); padding-bottom: 6px; }
#status.bad { color: var(--bad); }
</style>
<script>
window.MathJax = { tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]] },
                   options: { skipHtmlTags: ["script", "noscript", "style", "textarea", "pre", "code"] },
                   startup: { typeset: false } };
</script>
<script src="https://cdn.jsdelivr.net/npm/marked@4.3.0/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js" id="MathJax-script"></script>
</head><body>
<div id="status">Rendering __TITLE__ ...</div>
<div id="content"></div>
<script type="text/plain" id="src">__SOURCE__</script>
<script>
(function () {
  const src = document.getElementById("src").textContent;
  const code = [], math = [];
  let s = src.replace(/^ {0,3}```math[ \t]*\n([\s\S]*?)^ {0,3}```[ \t]*$/gm,
                      (m, t) => { math.push({ t: t, d: true }); return "\n\nMATHPH" + (math.length - 1) + "X\n\n"; });
  s = s.replace(/^```[\s\S]*?^```/gm, m => { code.push(m); return "\u0000C" + (code.length - 1) + "\u0000"; });
  s = s.replace(/\$`([^`\n]+)`\$/g, (m, t) => { math.push({ t: t, d: false }); return "MATHPH" + (math.length - 1) + "X"; });
  s = s.replace(/`[^`\n]*`/g, m => { code.push(m); return "\u0000C" + (code.length - 1) + "\u0000"; });
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (m, t) => { math.push({ t: t, d: true }); return "\n\nMATHPH" + (math.length - 1) + "X\n\n"; });
  s = s.replace(/(^|[^\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![0-9])/gm,
                (m, pre, t) => { math.push({ t: t, d: false }); return pre + "MATHPH" + (math.length - 1) + "X"; });
  s = s.replace(/\u0000C(\d+)\u0000/g, (m, i) => code[+i]);
  const esc = t => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  let html = marked.parse(s);
  html = html.replace(/MATHPH(\d+)X/g, (m, i) => {
    const x = math[+i];
    return x.d ? '<div class="dm">\\[' + esc(x.t) + "\\]</div>" : "\\(" + esc(x.t) + "\\)";
  });
  const content = document.getElementById("content");
  content.innerHTML = html;
  const status = document.getElementById("status");
  MathJax.startup.promise.then(() => MathJax.typesetPromise([content])).then(() => {
    const bad = content.querySelectorAll("mjx-merror");
    const shown = math.filter(x => x.d).length;
    status.textContent = math.length + " equations (" + shown + " displayed), " + bad.length + " that MathJax could not parse.";
    if (bad.length) { status.className = "bad"; }
    window.renderReport = { total: math.length, display: shown, errors: Array.from(bad).map(e => e.textContent) };
  });
})();
</script>
</body></html>
"""


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src = args[0] if args else os.path.join(ROOT, "docs", "MATH.md")
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.splitext(src)[0] + ".html"
    with open(src, encoding="utf-8") as f:
        text = f.read()
    page = PAGE.replace("__TITLE__", os.path.basename(src)).replace("__SOURCE__", text.replace("</script", "<\\/script"))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
