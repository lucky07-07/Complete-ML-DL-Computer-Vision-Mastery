"""Build the Machine Learning section from the lesson sources in this folder.

Each ml_chNN.py file defines CHAPTER = {folder, title, intro, lessons: [...]}.
For every lesson this script
  1. writes <lesson>/<slug>.ipynb from the lesson's code and EXECUTES it (nbclient),
  2. writes <lesson>/README.md in the 12-part format, pasting the real outputs,
then rewrites each chapter README, the Machine Learning README and the ML part
of PROGRESS.md so every lesson is listed and linked.

Usage (from the repo root):  py -3.13 website/lessons/make_ml.py [chapter-number ...]
"""
import importlib, re, sys, textwrap
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ML = ROOT / "02_Machine_Learning"
SITE = "https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/"
sys.path.insert(0, str(HERE))


def chapters():
    mods = sorted(p.stem for p in HERE.glob("ml_ch*.py"))
    return [importlib.import_module(m).CHAPTER for m in mods]


def nb_name(slug):
    return re.sub(r"^(\d+)_", r"\1_", slug).lower() + ".ipynb"


def run_notebook(path, title, code, timeout=600):
    cells = [nbf.v4.new_markdown_cell(f"# {title}\n\nNotebook for [the lesson notes](README.md). Run the cells in order with `Shift + Enter`, then change the numbers and run them again.")]
    for chunk in re.split(r"^# %%.*$", code.strip(), flags=re.M):
        if chunk.strip():
            cells.append(nbf.v4.new_code_cell(chunk.strip()))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbf.write(nb, path)
    out = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                out.append(o["text"])
            elif o.get("output_type") == "error":
                raise SystemExit(f"{path}: {o['ename']}: {o['evalue']}")
    return "".join(out).rstrip()


def bullets(items):
    return "\n".join(f"- {x}" for x in items)


def lesson_md(ch, L, out, prev_next):
    code = re.sub(r"^# %%.*\n", "", L["code"].strip(), flags=re.M)
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(L["how"], 1))
    sym = "\n".join(f"- ${a}$: {b}" for a, b in L["symbols"])
    rows = "\n".join(f"| {a} | {b} |" for a, b in zip(L["pros"] + [""] * 9, L["cons"] + [""] * 9) if a or b)
    qs = "\n\n".join(f"**Q{i}. {q}**\n{a}" for i, (q, a) in enumerate(L["questions"], 1))
    mcq = "\n\n".join(f"**{i}.** {q}\n" + " ".join(f"({'abcd'[j]}) {o}" for j, o in enumerate(opts)) for i, (q, opts, _, _) in enumerate(L["mcq"], 1))
    ans = "\n".join(f"{i}. **({'abcd'[k]}) {opts[k]}.** {why}" for i, (q, opts, k, why) in enumerate(L["mcq"], 1))
    bg = L.get("background")
    head = [f"**Time:** about {L.get('time', 15)} minutes", f"**Notebook:** [open the notebook]({nb_name(L['slug'])})"]
    if bg:
        head.append("**Helpful background (optional):** " + bg)
    prev, nxt = prev_next
    nav = " · ".join(x for x in [prev and f"Previous: [{prev[0]}]({prev[1]})", nxt and f"Next: [{nxt[0]}]({nxt[1]})"] if x)
    url = SITE + f"02_Machine_Learning/{ch['folder']}/{L['slug']}/"
    return f"""# {L['title']}

> {' · '.join(head)}

## Meaning

{L['meaning']}

## Why we need it

{bullets(L['why'])}

## How it works

{steps}

## Architecture

<!-- visual: {L['visual']} -->

> Interactive diagram: open this lesson on the [course website]({url}) to play, pause, step and change the settings.

{L['notice']}

## Input → output

| Input | Output |
|---|---|
| {L['io'][0]} | {L['io'][1]} |

## Formula

$$
{L['formula']}
$$

{sym}

## When to use it

{bullets(L['when'])}

## Example

{L['example']}

## Advantages and limitations

| Advantages | Limitations |
|---|---|
{rows}

## Common mistakes

{bullets(L['mistakes'])}

## Python implementation

```python
{code}
```

Output:

```text
{out}
```

## Quick questions

### Interview questions

{qs}

### Check yourself

{mcq}

<details>
<summary><b>Answers</b></summary>

{ans}

</details>

---

{nav}
"""


def chapter_md(ch, idx, n_ch):
    items = "\n".join(f"{i}. [{L['title']}]({L['slug']}/README.md): {L['line']}" for i, L in enumerate(ch["lessons"], 1))
    return f"""# {ch['title']}

{ch['intro']}

## Lessons

Start anywhere. Every lesson is open, and the order below is only a suggestion.

{items}

## Helpful background (optional)

{ch.get('background', 'None. Each lesson explains its own terms.')}

## Your progress

Tick what you finish on the [Progress](../../PROGRESS.md) page, in any order you like.

[All Machine Learning chapters](../README.md)
"""


def section_md(chs):
    rows = "\n".join(f"| [{c['title']}]({c['folder']}/README.md) | {len(c['lessons'])} | {c['intro'].split('.')[0]}. |" for c in chs)
    total = sum(len(c["lessons"]) for c in chs)
    return f"""# Phase 1 - Machine Learning

From "what is learning?" to boosting, clustering, tuning, interpretability and reinforcement learning: {len(chs)} chapters and {total} lessons. Every lesson has the same twelve parts, an interactive diagram you can play with, and a notebook that runs on any laptop.

**Learn now:** short, hands-on machine learning pages are also in the [Algorithm Atlas](../11_Algorithm_Atlas/01_Machine_Learning/README.md).

## Chapters

Start anywhere. Every chapter is open, and the order below is only a suggestion.

| Chapter | Lessons | What it covers |
|---|---|---|
{rows}

## Every lesson has the same twelve parts

Meaning · Why we need it · How it works · Architecture (interactive diagram) · Input → output · Formula · When to use it · Example · Advantages and limitations · Common mistakes · Python implementation · Quick questions

## Helpful background (optional)

Not required: you can start here directly. To revise first, see [Phase 0 Mathematics](../00_Mathematics/README.md) and [Phase 0 Python](../01_Python/README.md).

## Your progress

Tick what you finish on the [Progress](../PROGRESS.md) page, in any order you like.

[Back to the course home](../README.md)
"""


def progress_md(chs):
    lines = ["## Phase 1 - Machine Learning", ""]
    for c in chs:
        lines += [f"### {c['title']}", "", "| Done | Topic | Content |", "|:----:|-------|---------|"]
        lines += [f"| [ ] | [{L['title']}](02_Machine_Learning/{c['folder']}/{L['slug']}/README.md) | Available |" for L in c["lessons"]]
        lines.append("")
    lines += ["- [ ] **Beginner assessment, part 2**", ""]
    return "\n".join(lines)


def main():
    only = {int(a) for a in sys.argv[1:]}
    chs = chapters()
    for ci, ch in enumerate(chs, 1):
        d = ML / ch["folder"]; d.mkdir(parents=True, exist_ok=True)
        if not only or ci in only:
            Ls = ch["lessons"]
            for i, L in enumerate(Ls):
                ld = d / L["slug"]; ld.mkdir(exist_ok=True)
                out = run_notebook(ld / nb_name(L["slug"]), L["title"], L["code"])
                prev = (Ls[i - 1]["title"], f"../{Ls[i - 1]['slug']}/README.md") if i else None
                nxt = (Ls[i + 1]["title"], f"../{Ls[i + 1]['slug']}/README.md") if i + 1 < len(Ls) else None
                (ld / "README.md").write_text(lesson_md(ch, L, out, (prev, nxt)), encoding="utf-8")
                print("lesson", ch["folder"], L["slug"], flush=True)
        (d / "README.md").write_text(chapter_md(ch, ci, len(chs)), encoding="utf-8")
    (ML / "README.md").write_text(section_md(chs), encoding="utf-8")
    prog = ROOT / "PROGRESS.md"; s = prog.read_text(encoding="utf-8")
    s = re.sub(r"^## Phase 1 - Machine Learning\n.*?(?=^## )", progress_md(chs) + "\n", s, flags=re.M | re.S)
    prog.write_text(s, encoding="utf-8")
    print("chapters", len(chs), "lessons", sum(len(c["lessons"]) for c in chs))


if __name__ == "__main__":
    main()
