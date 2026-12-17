"""Check that every code link on an explainer page opens the function or name it shows.

Run: .venv\\Scripts\\python scripts/check_explainer_links.py docs/explainers/<page>.md
Outputs:
  printed  one line per link that does not land on its name, then the number of links checked and of misses;
           exit code 1 if any link misses.

A link is [`name`](https://github.com/smartadi/tpgdar/blob/<commit>/<path>#L<n>). It lands when line n of <path> at
<commit>, read with `git show`, defines `name`: "def name", "class name" or "name =" after any indentation. The companion
check for the page's numbers is scripts/check_explainer_numbers.py.
"""
import re
import subprocess
import sys

LINK = re.compile(r"\[`([^`]+)`\]\(https://github\.com/smartadi/tpgdar/blob/([0-9a-f]+)/([^#)]+)#L(\d+)\)")


def main(page):
    with open(page, encoding="utf-8") as f:
        links = LINK.findall(f.read())
    sources, misses = {}, 0
    for name, commit, path, line in links:
        if (commit, path) not in sources:
            shown = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True,
                                   encoding="utf-8", check=True)
            sources[commit, path] = shown.stdout.splitlines()
        lines = sources[commit, path]
        n = int(line)
        src = lines[n - 1].strip() if n <= len(lines) else ""
        if not re.match(rf"(def |class )?{re.escape(name)}\b", src):
            misses += 1
            print(f"miss: {name} -> {path}#L{n} at {commit}: {src[:70]!r}")
    print(f"{len(links)} links checked, {misses} not landing on their name")
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
