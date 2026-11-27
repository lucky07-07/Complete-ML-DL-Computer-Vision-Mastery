# Flowcharts: the five pipelines to remember

These five pictures summarise most of the course. Each lesson explains one box in detail; come back here to see how the boxes fit together.

[Back to Visual Learning](../README.md)

---

## A. The machine learning workflow

```mermaid
flowchart LR
    D["Dataset"] --> P["Preprocessing"] --> F["Feature<br/>Engineering"] --> M["Model"] --> T["Training"] --> E["Evaluation"] --> Pr["Prediction"]
    E -- "not good enough" --> F
```

**In plain words:** you collect examples (dataset), clean them (preprocessing: fix missing values, put numbers on the same scale), choose or create useful measurements (feature engineering), pick a model, let it adjust itself on the examples (training), check it on examples it has never seen (evaluation), and only then use it on real new cases (prediction). The arrow going back is the most important one: real projects loop many times.

Covered in: [ML Fundamentals](../../02_Machine_Learning/01_Fundamentals/README.md), [Data Preprocessing](../../01_Python/06_Data_Preprocessing/README.md), [Model Evaluation](../../02_Machine_Learning/06_Model_Evaluation/README.md).

---

## B. A neural network

```mermaid
flowchart LR
    I["Input<br/>(numbers)"] --> H1["Hidden layer 1<br/>weights + activation"] --> H2["Hidden layer 2<br/>weights + activation"] --> O["Output<br/>(prediction)"]
    O -. "error flows backwards<br/>(backpropagation)" .-> H1
```

**In plain words:** the input numbers go through layers. Each layer multiplies them by its weights, adds a bias and passes the result through an activation function, a small bend that lets the network learn curved patterns. The output is compared with the right answer. The error is then sent backwards to tell every weight how to change.

Covered in: [Neural Networks](../../03_Deep_Learning/01_Neural_Networks/README.md), [Backpropagation](../../03_Deep_Learning/03_Backpropagation/README.md).

---

## C. A convolutional neural network (CNN)

```mermaid
flowchart LR
    Img["Image<br/>H x W x 3"] --> C["Convolution<br/>small filters slide over the image"] --> R["ReLU<br/>keep positives"] --> Pl["Pooling<br/>shrink"] --> FM["Feature maps<br/>edges, then shapes, then parts"] --> Cl["Classifier<br/>'cat' 0.92"]
```

**In plain words:** small filters slide across the image looking for simple patterns such as edges. ReLU keeps the strong responses. Pooling shrinks the map so later filters see a larger area. Stacking these blocks builds up from edges to shapes to object parts. A final classifier turns the features into class probabilities.

Covered in: [CNN](../../03_Deep_Learning/06_CNN/README.md), [CNN Architectures](../../04_Computer_Vision/04_CNN_Architectures/README.md).

---

## D. An object detector

```mermaid
flowchart LR
    Img["Image"] --> B["Backbone<br/>extracts features"] --> N["Neck<br/>mixes features from<br/>different scales"] --> H["Detection head<br/>predicts boxes + classes"] --> NMS["Remove duplicate boxes<br/>(NMS)"] --> Out["Bounding boxes<br/>with labels and scores"]
```

**In plain words:** the backbone is usually a classification network reused to describe the image. The neck combines fine detail (good for small objects) with coarse context (good for large objects). The head predicts, for many positions, whether there is an object, what it is, and where its box is. Many boxes overlap the same object, so Non-Maximum Suppression keeps the best one. Some newer detectors such as DETR are designed so that this last step is not needed.

Covered in: [Object Detection](../../04_Computer_Vision/06_Object_Detection/README.md).

---

## E. A Vision Transformer

```mermaid
flowchart LR
    Img["Image"] --> Pa["Cut into patches<br/>e.g. 16 x 16 pixels"] --> Em["Patch embeddings<br/>+ position embeddings"] --> At["Self-attention<br/>every patch looks at every patch"] --> MLP["MLP<br/>per patch"] --> Out["Output<br/>class / features"]
    MLP -- "repeat L times" --> At
```

**In plain words:** the image is cut into small squares (patches). Each patch becomes a list of numbers (an embedding), and a position embedding records where it came from. In self-attention, each patch decides how much to borrow from every other patch, so a patch of an ear can use information from a patch of an eye. A small network (MLP) then processes each patch. This attention + MLP block is repeated many times.

Covered in: [Transformers](../../03_Deep_Learning/11_Transformers/README.md), [Vision Transformers](../../04_Computer_Vision/08_Vision_Transformers/README.md).
