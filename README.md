# Complete ML, DL & Computer Vision Mastery

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-classical%20ML-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-computer%20vision-5C3EE8?logo=opencv&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A self-study course that goes from "what is a number to a computer?" all the way to Vision Transformers, diffusion models and current research. Every topic is explained in plain English first, then with pictures, then with maths, then with working Python.

**Read it as a website:** [lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/). It has a live ASCII explainer for every topic (pause, step and scrub through the real algorithm), flashcards, an MCQ quiz and a progress tracker that remembers your ticks.

> **Who is this for?** Anyone who knows school-level maths and wants to *understand* machine learning, not just call library functions. No prior ML, statistics or programming knowledge is assumed.

---

## How the course is built

Each lesson follows the same 16-part structure, so you always know where to look:

| # | Section | What you get |
|---|---------|--------------|
| 1 | Simple Definition | One idea in everyday words |
| 2 | Why Do We Need It? | The problem it solves |
| 3 | Real-World Example | Something you have seen in real life |
| 4 | How Does It Work? | Step-by-step mechanism |
| 5 | Visual Explanation | Diagrams and plots that explain, not decorate |
| 6 | Mathematical Understanding | Formulas with every symbol explained, plus a solved example |
| 7 | Python Implementation | Runnable code, usually from scratch first |
| 8 | Code Explanation | Line-by-line walkthrough |
| 9 | Practical Applications | Where industry uses it |
| 10 | Advantages and Limitations | Honest trade-offs |
| 11 | Comparison | How it relates to similar methods |
| 12 | Interview Questions | 5 beginner, 5 intermediate, 5 advanced, 3 scenario |
| 13 | MCQs | 10 questions with answers and explanations |
| 14 | Practice Exercises | Things to try yourself |
| 15 | Quick Revision | One-page summary |
| 16 | Further Reading | Books, papers, official docs |

The blank template is in [templates/TOPIC_TEMPLATE.md](templates/TOPIC_TEMPLATE.md).

---

## The learning path

```mermaid
flowchart LR
    M["Phase 0A<br/>Mathematics"] --> ML["Phase 1<br/>Machine Learning"]
    P["Phase 0B<br/>Python"] --> ML
    ML --> DL["Phase 2<br/>Deep Learning"]
    DL --> CV["Phase 3<br/>Computer Vision"]
    CV --> R["Phase 4<br/>Latest Research"]
    ML -.-> PR["Projects"]
    DL -.-> PR
    CV -.-> PR
    R -.-> PR
```

Solid arrows show the order to study. Dotted arrows show that projects open up as you finish each phase. Mathematics and Python can be studied side by side. The full plan with every topic is in [ROADMAP.md](ROADMAP.md).

| Phase | Folder | What you will be able to do |
|-------|--------|-----------------------------|
| 0A | [00_Mathematics](00_Mathematics/README.md) | Read and derive the formulas used in ML |
| 0B | [01_Python](01_Python/README.md) | Write NumPy, Pandas and plotting code confidently |
| 1 | [02_Machine_Learning](02_Machine_Learning/README.md) | Build, evaluate and compare classical ML models |
| 2 | [03_Deep_Learning](03_Deep_Learning/README.md) | Build and train neural networks in PyTorch |
| 3 | [04_Computer_Vision](04_Computer_Vision/README.md) | Classify, detect and segment images; use ViTs and CLIP |
| 4 | [05_Latest_AI_Research](05_Latest_AI_Research/README.md) | Read current papers and judge what is production-ready |
| - | [06_Hands_On_Projects](06_Hands_On_Projects/README.md) | End-to-end portfolio projects |
| - | [07_Interview_Preparation](07_Interview_Preparation/README.md) | Answer ML / DL / CV interview questions |
| - | [08_Quizzes_and_Assessments](08_Quizzes_and_Assessments/README.md) | Test yourself, with separate answer keys |
| - | [09_Visual_Learning](09_Visual_Learning/README.md) | Revise from the big-picture diagrams |
| - | [10_References](10_References/README.md) | Books, papers and documentation |
| - | [11_Algorithm_Atlas](11_Algorithm_Atlas/README.md) | One hands-on page per algorithm |

**Start here:** [Lesson 00 - What is mathematics, and why does a computer need it to learn?](00_Mathematics/00_Why_Mathematics/README.md)

Track what you have finished in [PROGRESS.md](PROGRESS.md).

---

## Setup

```bash
git clone <this-repo-url>
cd Complete-ML-DL-Computer-Vision-Mastery

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

- **Phase 0 and Phase 1 run on any laptop.** No GPU is needed.
- **PyTorch:** `requirements.txt` installs the default build. For a GPU build, use the selector at [pytorch.org/get-started](https://pytorch.org/get-started/locally/) and install that first.
- **Heavy lessons** state their hardware and memory needs at the top and offer a smaller CPU-friendly version.

### Build the website locally (optional)

```bash
pip install -r website/requirements.txt
python website/build.py
mkdocs serve -f mkdocs.gen.yml      # then open http://127.0.0.1:8000
```

`website/build.py` copies the lessons into `.site_docs/` and adds the website-only parts: the animated figures, the Visual Lab, the revision deck built from each lesson's interview questions and MCQs, and the progress tracker. The visuals live in `website/assets/js/ascii-scenes.js`. Each one runs the real algorithm from a fixed random seed, and everything on screen is driven by a single step counter, so you can pause, step and scrub to any moment.

## How to use a lesson

1. Read the lesson's `README.md` from top to bottom. It is written to make sense without running anything.
2. Open the lesson's notebook and run it cell by cell. Change the numbers and see what happens.
3. Answer the MCQs *before* opening the answers.
4. Do at least two practice exercises.
5. Tick the topic in [PROGRESS.md](PROGRESS.md).
6. Come back a week later and re-read only the Quick Revision section.

## Repository layout

```
Complete-ML-DL-Computer-Vision-Mastery/
├── README.md  ROADMAP.md  PROGRESS.md  CONTRIBUTING.md  requirements.txt  LICENSE
├── templates/                     lesson template
├── 00_Mathematics/                Phase 0A  (lesson 00 + 5 topic folders)
├── 01_Python/                     Phase 0B
├── 02_Machine_Learning/           Phase 1
├── 03_Deep_Learning/              Phase 2
├── 04_Computer_Vision/            Phase 3
├── 05_Latest_AI_Research/         Phase 4
├── 06_Hands_On_Projects/          Beginner / Intermediate / Advanced
├── 07_Interview_Preparation/
├── 08_Quizzes_and_Assessments/
├── 09_Visual_Learning/
├── 10_References/
└── 11_Algorithm_Atlas/         one page per algorithm
```

Each lesson lives in its own folder:

```
00_Why_Mathematics/
├── README.md           the notes (16 sections)
├── 00_why_mathematics.ipynb   runnable notebook, outputs included
└── images/             figures produced by the notebook
```

## Ground rules for the content

- Concepts come before code. Code comes before libraries.
- No invented results. Every number in a lesson comes from running its notebook.
- Every paper is cited with its primary source. Established methods and experimental research are labelled differently.
- Datasets are never committed. Lessons download public datasets and state their licence.

## License

Code and notes are released under the [MIT License](LICENSE).
