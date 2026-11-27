# 10 - Semi-Supervised and Self-Supervised Learning

Learning when labels are scarce. Semi-supervised methods use a few labels plus many unlabelled examples (self-training, label propagation). Self-supervised methods invent their own training task from unlabelled data (contrastive learning, masked modelling, BYOL and DINO) and learn features that a small labelled set can then use.

## Lessons

Start anywhere. Every lesson is open, and the order below is only a suggestion.

1. [Self-Training and Pseudo-Labelling](01_Self_Training_and_Pseudo_Labelling/README.md): the model labels its own most confident guesses and learns from them
2. [Label Propagation](02_Label_Propagation/README.md): labels flow along a graph of nearest neighbours
3. [Contrastive Learning (SimCLR and MoCo)](03_Contrastive_Learning/README.md): pull two views of the same example together, push the others apart
4. [Masked Modelling, BYOL and DINO](04_Masked_Modelling_BYOL_DINO/README.md): learn by filling in what was hidden, or by matching a teacher

## Helpful background (optional)

Logistic regression and k-nearest neighbours (chapter 02) are the models used here; the contrastive and masked-modelling code uses a small PyTorch network.

## Your progress

Tick what you finish on the [Progress](../../PROGRESS.md) page, in any order you like.

[All Machine Learning chapters](../README.md)
