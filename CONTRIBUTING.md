# Contributing

This is a personal learning course, but corrections are welcome. If you find a wrong formula, a broken notebook or a confusing explanation, please open an issue.

## Rules every lesson follows

1. **Plain English first.** Explain the idea as if to a 10th-grade student before any formula. Define every technical word the first time it appears.
2. **Use the template.** Every lesson uses the 16 sections in [templates/TOPIC_TEMPLATE.md](templates/TOPIC_TEMPLATE.md).
3. **Concepts before code, code before libraries.** Implement from scratch with NumPy first, then show the library version.
4. **No invented numbers.** Every number in the notes must come from running the lesson's notebook, or from a cited source.
5. **Cite primary sources.** Link the original paper (arXiv, conference proceedings) and the official code or documentation. Label methods as *established* or *experimental*.
6. **Diagrams must explain something.** Every figure needs a caption saying what to notice.
7. **CPU first.** If a lesson needs a GPU, say so at the top, give memory needs, and provide a smaller CPU version.
8. **No data or weights in git.** Lessons download public datasets and state the dataset's licence.

## Lesson folder layout

```
NN_Topic_Name/
├── README.md              notes in the 16-section format
├── NN_topic_name.ipynb    notebook, executed, outputs kept
└── images/                figures saved by the notebook
```

## Before submitting

- Run the notebook top to bottom: `jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb`
- Check that every relative link in the README opens.
- Update [PROGRESS.md](PROGRESS.md) and the parent folder's README.
