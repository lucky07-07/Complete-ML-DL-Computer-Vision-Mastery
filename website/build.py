"""Build the website source from the course files.

The Markdown in the repository stays GitHub-friendly. This script copies it into
.site_docs/, adds the website-only pieces (animated figures, home page, visuals,
revision deck, progress tracker) and writes mkdocs.gen.yml with the navigation.

    python website/build.py
    mkdocs build -f mkdocs.gen.yml        # or: mkdocs serve -f mkdocs.gen.yml
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "website"
OUT = ROOT / ".site_docs"
SKIP_DIRS = {".git", ".github", "website", "site", ".site_docs", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}
COPY_EXT = {".md", ".ipynb", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}

# Which animated figure appears at the top of which page (folder -> scene ids)
SCENES = {
    "00_Mathematics": ["everything-is-numbers"],
    "00_Mathematics/00_Why_Mathematics": ["everything-is-numbers", "gradient-descent"],
    "00_Mathematics/01_Algebra": ["function-machine", "exp-log"],
    "00_Mathematics/01_Algebra/01_Variables_and_Functions": ["function-machine"],
    "00_Mathematics/01_Algebra/02_Linear_Equations": ["two-lines"],
    "00_Mathematics/01_Algebra/03_Graphs_and_Coordinates": ["slope-intercept"],
    "00_Mathematics/01_Algebra/04_Exponents_and_Logarithms": ["exp-log"],
    "00_Mathematics/02_Probability_Statistics": ["galton-board"],
    "00_Mathematics/03_Linear_Algebra": ["matrix-transform"],
    "00_Mathematics/04_Calculus": ["gradient-descent"],
    "00_Mathematics/05_Optimization": ["gradient-descent"],
    "03_Deep_Learning": ["neural-network"],
    "03_Deep_Learning/01_Neural_Networks": ["neural-network"],
    "03_Deep_Learning/03_Backpropagation": ["neural-network"],
    "03_Deep_Learning/04_Optimization": ["gradient-descent"],
    "03_Deep_Learning/06_CNN": ["convolution"],
    "03_Deep_Learning/10_Diffusion_Models": ["diffusion"],
    "03_Deep_Learning/11_Transformers": ["attention"],
    "04_Computer_Vision": ["resolution"],
    "04_Computer_Vision/01_Image_Fundamentals": ["resolution", "edge-detection"],
    "04_Computer_Vision/03_Traditional_CV": ["edge-detection"],
    "04_Computer_Vision/06_Object_Detection": ["iou-detection"],
    "04_Computer_Vision/07_Image_Segmentation": ["segmentation-dice"],
    "04_Computer_Vision/08_Vision_Transformers": ["vit-patches"],
}

REPO = "https://github.com/lucky07-07/Complete-ML-DL-Computer-Vision-Mastery"
LINK_RE = re.compile(r"(\]\()([^)\s]+)(\))")


def h1(text: str, fallback: str) -> str:
    m = re.search(r"^# (.+)$", text, re.M)
    return m.group(1).strip() if m else fallback


def copy_tree() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        rel = Path(dirpath).relative_to(ROOT)
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix.lower() in COPY_EXT:
                dst = OUT / rel / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)


def rewrite_md(path: Path) -> None:
    rel_dir = path.parent.relative_to(OUT)
    text = path.read_text(encoding="utf-8")

    # 1. links to the repository README now go to the website home
    def fix(m: re.Match) -> str:
        target = m.group(2)
        if target.startswith(("http", "#", "mailto:")):
            return m.group(0)
        base, _, anchor = target.partition("#")
        resolved = (path.parent / base).resolve()
        if resolved == (OUT / "LICENSE").resolve() or base == "LICENSE":
            return m.group(1) + REPO + "/blob/main/LICENSE" + m.group(3)
        if resolved == (OUT / "README.md").resolve():
            new = os.path.relpath(OUT / "index.md", path.parent).replace(os.sep, "/")
            return m.group(1) + new + ("#" + anchor if anchor else "") + m.group(3)
        return m.group(0)

    text = LINK_RE.sub(fix, text)

    # 2. markdown inside <details> (MCQ answers) needs md_in_html
    text = text.replace("<details>", '<details markdown="1">')

    # 3. animated figures under the page title
    key = rel_dir.as_posix()
    if path.name == "README.md" and key in SCENES:
        figs = "\n".join(f'<div class="ink-figure" data-scene="{s}"></div>' for s in SCENES[key])
        cls = "ink-figs two" if len(SCENES[key]) > 1 else "ink-figs"
        text = re.sub(r"^(# .+\n)", lambda m: m.group(1) + f'\n<div class="{cls}">\n{figs}\n</div>\n', text, count=1, flags=re.M)

    # 3b. a full hands-on explainer wherever a page asks for one: <!-- visual: scene-id -->
    text = re.sub(r"^> Interactive diagram: open this lesson on the \[course website\].*\n\n?", "", text, flags=re.M)
    text = re.sub(r"<!-- visual: ([\w-]+) -->", r'<div class="ink-sheet bare" data-scene="\1"></div>', text)

    # 4. progress tracker: checkboxes inside tables become real inputs
    if path == OUT / "PROGRESS.md":
        text = re.sub(r"^\| \[ \] \|", '| <input type="checkbox" class="track"> |', text, flags=re.M)
        text = text.replace("# Progress Tracker\n", '# Progress Tracker\n\n<div id="progress-summary"></div>\n', 1)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------ revision deck
def md_inline(s: str) -> str:
    """Tiny Markdown-to-HTML for card text: code, bold, italics, maths."""
    s = s.strip()
    s = re.sub(r"\$\$(.+?)\$\$", r"\\[\1\\]", s)
    s = re.sub(r"\$(.+?)\$", r"\\(\1\\)", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return s.replace("\n", " ")


def section(text: str, name: str) -> str:
    """Body of the '## <name>' section (case-insensitive), up to the next '## ' heading."""
    m = re.search(rf"^## {re.escape(name)}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S | re.I)
    return m.group(1) if m else ""


def subsection(text: str, name: str) -> str:
    m = re.search(rf"^### {re.escape(name)}\s*$(.*?)(?=^### |\Z)", text, re.M | re.S | re.I)
    return m.group(1) if m else ""


def parse_lesson(path: Path) -> dict | None:
    text = path.read_text(encoding="utf-8")
    quick = bool(re.search(r"^## Quick questions\s*$", text, re.M | re.I))
    if not quick and not re.search(r"^## Quick revision\s*$", text, re.M | re.I):
        return None
    rel = path.parent.relative_to(OUT).as_posix()
    lesson = {"title": h1(text, rel), "url": rel + "/", "cards": [], "mcqs": [], "summary": ""}
    # flashcards from interview questions, tagged by level heading
    level = "Beginner"
    iq = subsection(section(text, "Quick questions"), "Interview questions") if quick else section(text, "Interview questions")
    for block in re.split(r"^### ", iq, flags=re.M):
        head = block.split("\n", 1)[0].strip()
        if head in {"Beginner", "Intermediate", "Advanced", "Scenario-based"}:
            level = head
        for m in re.finditer(r"\*\*([QS]\d+)\. (.+?)\*\*\n(.+?)(?=\n\n|\Z)", block, re.S):
            lesson["cards"].append({"id": f"{rel}#{m.group(1)}", "level": level, "q": md_inline(m.group(2)), "a": md_inline(m.group(3))})
    # MCQs
    mcq = subsection(section(text, "Quick questions"), "Check yourself") if quick else section(text, "Test yourself")
    answers = {}
    det = re.search(r"<details>(.*?)</details>", mcq, re.S)
    if det:
        for m in re.finditer(r"^(\d+)\. \*\*\(([a-d])\)(.*?)\*\*(.*)$", det.group(1), re.M):
            answers[int(m.group(1))] = (m.group(2), md_inline((m.group(3) + m.group(4)).strip(" .") ))
    for m in re.finditer(r"^\*\*(\d+)\.\*\* (.+?)\n(\(a\).+)$", mcq, re.M):
        n = int(m.group(1))
        opts = re.findall(r"\(([a-d])\) (.+?)(?=\s\([a-d]\) |$)", m.group(3))
        if n in answers and len(opts) == 4:
            lesson["mcqs"].append({"q": md_inline(m.group(2)), "options": [md_inline(o[1]) for o in opts],
                                   "answer": "abcd".index(answers[n][0]), "why": answers[n][1]})
    lesson["summary"] = (section(text, "Meaning") if quick else section(text, "Quick revision")).strip().strip("-").strip()
    return lesson


def write_pages(lessons: list[dict]) -> None:
    (OUT / "assets").mkdir(exist_ok=True)
    shutil.copytree(WEB / "assets", OUT / "assets", dirs_exist_ok=True)
    (OUT / "assets" / "data").mkdir(exist_ok=True)
    (OUT / "assets" / "data" / "revision.json").write_text(json.dumps(lessons, ensure_ascii=False, indent=1), encoding="utf-8")

    readme = (OUT / "README.md").read_text(encoding="utf-8")
    (OUT / "guide.md").write_text(readme.replace("# Complete ML, DL & Computer Vision Mastery", "# How to use this course", 1), encoding="utf-8")
    (OUT / "README.md").unlink()

    (OUT / "index.md").write_text(
        "---\ntemplate: home.html\ntitle: Home\nhide: [navigation, toc, footer]\n---\n", encoding="utf-8")

    (OUT / "visuals").mkdir(exist_ok=True)
    (OUT / "visuals" / "index.md").write_text(
        "---\nhide: [navigation, toc]\n---\n# Visual Lab\n\n"
        "Every topic has a live ASCII explainer. Each one runs the **real algorithm** with a fixed random seed, "
        "so what you see is what the maths does. Open one to **pause, step and scrub** through it, phase by phase.\n\n"
        '<div id="gallery"></div>\n', encoding="utf-8")
    (OUT / "visuals" / "explainer.md").write_text(
        "---\nhide: [navigation, toc]\ntitle: Explainer\n---\n"
        '<div class="ink-sheet" data-scene-from-hash></div>\n\n'
        "**Keys:** <kbd>Space</kbd> play / pause, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> step. Drag the timeline to scrub.\n\n"
        '<div id="explainer-more"></div>\n', encoding="utf-8")

    (OUT / "revise").mkdir(exist_ok=True)
    parts = ["---\nhide: [navigation, toc]\n---\n# Revise\n",
             "Three ways to revise. Everything you mark is saved in this browser only.\n",
             '<div id="revise-app" class="arithmatex"></div>\n', "## Quick revision sheets\n"]
    for les in lessons:
        parts.append(f"### [{les['title']}](../{les['url']}README.md)\n\n{les['summary']}\n")
    (OUT / "revise" / "index.md").write_text("\n".join(parts), encoding="utf-8")


# --------------------------------------------------------------- navigation
NAV_TITLES = {
    "00_Mathematics/00_Why_Mathematics": "00 · Why mathematics?",
    "00_Mathematics/01_Algebra": "01 · Algebra",
    "00_Mathematics/01_Algebra/01_Variables_and_Functions": "01 · Variables and functions",
    "00_Mathematics/01_Algebra/02_Linear_Equations": "02 · Linear equations",
    "00_Mathematics/01_Algebra/03_Graphs_and_Coordinates": "03 · Graphs and coordinates",
    "00_Mathematics/01_Algebra/04_Exponents_and_Logarithms": "04 · Exponents and logarithms",
}


def nav_for(dir_rel: Path) -> list | str:
    d = OUT / dir_rel
    items: list = []
    readme = d / "README.md"
    if readme.exists():
        items.append((dir_rel / "README.md").as_posix())
    for nb in sorted(d.glob("*.ipynb")):
        items.append({"Notebook": (dir_rel / nb.name).as_posix()})
    for md in sorted(p for p in d.glob("*.md") if p.name != "README.md"):   # e.g. chapter quizzes
        items.append({h1(md.read_text(encoding="utf-8"), md.stem): (dir_rel / md.name).as_posix()})
    for sub in sorted(p for p in d.iterdir() if p.is_dir() and p.name not in {"images", "assets"}):
        if not (sub / "README.md").exists():
            continue
        title = NAV_TITLES.get((dir_rel / sub.name).as_posix()) or h1((sub / "README.md").read_text(encoding="utf-8"), sub.name)
        items.append({title: nav_for(dir_rel / sub.name)})
    return items if len(items) != 1 or not isinstance(items[0], str) else items[0]


def write_nav() -> None:
    def sec(folder: str, title: str | None = None):
        t = title or re.sub(r"^Phase \w+ - ", "", h1((OUT / folder / "README.md").read_text(encoding="utf-8"), folder))
        return {t: nav_for(Path(folder))}

    nav = [
        {"Home": "index.md"},
        {"Course": [{"How to use this course": "guide.md"}, {"Roadmap": "ROADMAP.md"},
                    sec("00_Mathematics"), sec("01_Python"), sec("02_Machine_Learning"),
                    sec("03_Deep_Learning"), sec("04_Computer_Vision"), sec("05_Latest_AI_Research")]},
        {"Atlas": nav_for(Path("11_Algorithm_Atlas"))},
        {"Visual Lab": [{"Gallery": "visuals/index.md"}, {"Explainer": "visuals/explainer.md"}]},
        {"Revise": "revise/index.md"},
        {"Practice": [sec("06_Hands_On_Projects", "Projects"), sec("07_Interview_Preparation", "Interview Prep"),
                      sec("08_Quizzes_and_Assessments", "Quizzes")]},
        {"Progress": "PROGRESS.md"},
        {"Reference": [sec("09_Visual_Learning", "Diagrams"), sec("10_References", "Books & Papers")]},
    ]
    gen = {"INHERIT": "mkdocs.yml", "nav": nav}
    (ROOT / "mkdocs.gen.yml").write_text(json.dumps(gen, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    copy_tree()
    lessons = []
    for md in sorted(OUT.rglob("*.md")):
        if md.name == "README.md" and any(md.parent.glob("*.ipynb")):
            les = parse_lesson(md)
            if les:
                lessons.append(les)
    for md in sorted(OUT.rglob("*.md")):
        rewrite_md(md)
    # notebooks render at <lesson>/<notebook>/, so their link to the lesson notes becomes ../
    for nb in OUT.rglob("*.ipynb"):
        text = nb.read_text(encoding="utf-8")
        if "](README.md)" in text:
            nb.write_text(text.replace("](README.md)", "](../)"), encoding="utf-8")
    write_pages(lessons)
    write_nav()
    n_cards = sum(len(l["cards"]) for l in lessons)
    n_mcq = sum(len(l["mcqs"]) for l in lessons)
    print(f"site source ready: {len(lessons)} lesson(s), {n_cards} flashcards, {n_mcq} MCQs")


if __name__ == "__main__":
    main()
