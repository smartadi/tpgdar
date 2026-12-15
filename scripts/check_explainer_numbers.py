r"""Self-check for an explainer page: is every decimal number on the page found in a source that a script wrote?

Approved by Aditya 2026-12-15 ("Approve", gate block in L-2026-12-15-c).  A number on the page with d decimals counts as
found when a source holds a number of the same sign that rounds to it at d decimals, |s - v| <= 0.5 * 10^-d (so +0.290 on
the page is found from +0.2897 in a log).  Comma-grouped integers (140,412) must appear verbatim.  Sources: docs/MATH.md,
RESULTS.md, RESEARCH_LOG.md, figures/deck/b_numbers.json and the run logs out/24_ios.log, out/24_ios_null.log and
out/25_null.log.  Text inside <code>, <script> and <style> is skipped.

Run:  .venv\Scripts\python scripts/check_explainer_numbers.py docs/explainers/model-b-1112.html
Outputs: printed only: how many numbers were checked and each one not found, with the text around it.
"""

import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ["docs/MATH.md", "RESULTS.md", "RESEARCH_LOG.md", "out/24_ios.log", "out/24_ios_null.log", "out/25_null.log"]
JSON = "figures/deck/b_numbers.json"
DEC = re.compile(r"(?<![\w.])([+\-−]?)(\d+)\.(\d+)")
GROUPED = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")


def page_text(path):
    s = open(path, encoding="utf-8").read()
    s = re.sub(r"<script.*?</script>", " ", s, flags=re.S)
    s = re.sub(r"<style.*?</style>", " ", s, flags=re.S)
    s = re.sub(r"<code>.*?</code>", " ", s, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    return html.unescape(s)


def numbers(text):
    out = []
    for m in DEC.finditer(text):
        sign = -1 if m.group(1) in ("-", "−") else 1
        out.append((sign * float(f"{m.group(2)}.{m.group(3)}"), len(m.group(3)), m.start()))
    return out


def flatten(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from flatten(v)
    elif isinstance(x, list):
        for v in x:
            yield from flatten(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)


def main(page):
    src_text = ""
    for p in SOURCES:
        fp = os.path.join(ROOT, p)
        if os.path.exists(fp):
            src_text += open(fp, encoding="utf-8", errors="replace").read() + "\n"
        else:
            print("missing source:", p)
    vals = [v for v, _, _ in numbers(src_text)]
    with open(os.path.join(ROOT, JSON)) as fh:
        vals += list(flatten(json.load(fh)))
    signed = set(round(v, 12) for v in vals)

    text = page_text(os.path.join(ROOT, page))
    nums = numbers(text)
    missing = []
    for v, d, pos in nums:
        tol = 0.5 * 10 ** -d + 1e-12
        # the sign must match: a number on the page without a sign is read as positive
        if not any(abs(s - v) <= tol for s in signed):
            missing.append((v, text[max(0, pos - 60):pos + 30].replace("\n", " ")))
    groups = GROUPED.findall(text)
    gmiss = [g for g in groups if g not in src_text]
    print(f"{len(nums)} decimal numbers checked, {len(missing)} not found; "
          f"{len(groups)} grouped integers checked, {len(gmiss)} not found")
    for v, ctx in missing:
        print(f"  not found: {v}  ...{' '.join(ctx.split())}...")
    for g in gmiss:
        print(f"  not found: {g}")


if __name__ == "__main__":
    main(sys.argv[1])
