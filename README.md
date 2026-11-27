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

Each lesson is short and follows the same order, so you always know where to look:

| Part | What you get |
|---|---|
| The idea | The concept in everyday words, with new words defined |
| Why it matters | Three reasons, tied to ML |
| Example | One real-life case, then the ML version |
| Picture it | Figures from the notebook and a live visual |
| The maths | Formulas with every symbol explained, plus a solved example |
| In Python | Runnable code; the full notebook sits next to the notes |
| Interview questions | 8 questions (beginner, intermediate, advanced, scenario) |
| Test yourself | 6 MCQs with explained answers |
| Practice | 5 things to try |
| Quick revision | The whole lesson in a few bullets |
| Further reading | 3 trusted sources |

The blank template is the [lesson template](templates/TOPIC_TEMPLATE.md).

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

The arrows show one suggested path, not a rule: every subject is open, so start wherever you like. Solid arrows mean "helps to know first"; dotted arrows point to projects that use those skills. The full plan with every topic is on the [Roadmap](ROADMAP.md).

| Level | Subject | What you will be able to do |
|-------|--------|-----------------------------|
| 0A | [Mathematics](00_Mathematics/README.md) | Read and derive the formulas used in ML |
| 0B | [Python](01_Python/README.md) | Write NumPy, Pandas and plotting code confidently |
| 1 | [Machine Learning](02_Machine_Learning/README.md) | Build, evaluate and compare classical ML models |
| 2 | [Deep Learning](03_Deep_Learning/README.md) | Build and train neural networks in PyTorch |
| 3 | [Computer Vision](04_Computer_Vision/README.md) | Classify, detect and segment images; use ViTs and CLIP |
| 4 | [Latest AI Research](05_Latest_AI_Research/README.md) | Read current papers and judge what is production-ready |
| - | [Hands On Projects](06_Hands_On_Projects/README.md) | End-to-end portfolio projects |
| - | [Interview Preparation](07_Interview_Preparation/README.md) | Answer ML / DL / CV interview questions |
| - | [Quizzes and Assessments](08_Quizzes_and_Assessments/README.md) | Test yourself, with separate answer keys |
| - | [Visual Learning](09_Visual_Learning/README.md) | Revise from the big-picture diagrams |
| - | [References](10_References/README.md) | Books, papers and documentation |
| - | [Algorithm Atlas](11_Algorithm_Atlas/README.md) | One hands-on page per algorithm |

**New to all this?** A good first page is [Lesson 00 - What is mathematics, and why does a computer need it to learn?](00_Mathematics/00_Why_Mathematics/README.md)

Already know the basics? Jump straight into any subject above, or the [Algorithm Atlas](11_Algorithm_Atlas/README.md). Track what you finish on the [Progress](PROGRESS.md) page, in any order.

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

1. Read the lesson page from top to bottom. It is written to make sense without running anything.
2. Open the lesson's notebook and run it cell by cell. Change the numbers and see what happens.
3. Answer the MCQs *before* opening the answers.
4. Do at least two practice exercises.
5. Tick the topic on the [Progress](PROGRESS.md) page.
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
├── README.md           the notes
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
