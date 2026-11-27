# Roadmap

This is the full study plan. Topics are listed in a suggested order, but nothing is locked: jump to any topic you like. Each phase ends with a checkpoint: a quiz, and the projects you are now ready to build.

```mermaid
flowchart TD
    W["Lesson 00<br/>Why maths?"] --> AL["Algebra"]
    AL --> PS["Probability &<br/>Statistics"]
    AL --> LA["Linear Algebra"]
    LA --> CA["Calculus"]
    CA --> OP["Optimization &<br/>Gradient Descent"]
    PY["Python, NumPy,<br/>Pandas, Plotting"] --> MLF
    PS --> MLF["ML Fundamentals"]
    OP --> MLF
    MLF --> SUP["Supervised"]
    MLF --> EVAL["Model Evaluation"]
    MLF --> UNS["Unsupervised"]
    SUP --> NN["Neural Networks"]
    NN --> BP["Loss, Backprop,<br/>Optimizers"]
    BP --> PT["PyTorch"]
    PT --> CNN["CNN"]
    IMG["Image Fundamentals<br/>+ OpenCV"] --> CNN
    CNN --> ARCH["CNN Architectures"]
    ARCH --> DET["Detection &<br/>Segmentation"]
    PT --> TR["Transformers"]
    TR --> VIT["Vision Transformers,<br/>CLIP, DINO"]
    ARCH --> VIT
    VIT --> RES["Phase 4: Research"]
    DET --> RES
```

Read the arrows as "helps to know first". For example, Calculus makes Optimization easier, and Image Fundamentals and PyTorch make CNNs easier. Image Fundamentals only needs Phase 0, so you can start it early if you like.

---

## Phase 0A - Mathematics  ([folder](00_Mathematics/README.md))

| Order | Topic | Why it matters for ML |
|------:|-------|-----------------------|
| 00 | What is mathematics, and why does a computer need it? | The map for everything below |
| 01 | Basic algebra, variables and functions | A model *is* a function |
| 02 | Linear equations | The simplest model, linear regression, is one |
| 03 | Graphs and coordinate systems | How to see data and models |
| 04 | Exponents and logarithms | Sigmoid, softmax, log loss |
| 05 | Probability | Models output probabilities |
| 06 | Conditional probability | "Probability of spam *given* these words" |
| 07 | Bayes' theorem | Naive Bayes, reasoning under uncertainty |
| 08 | Mean, median, mode | Summarising data |
| 09 | Variance and standard deviation | Spread, scaling, the bias-variance idea |
| 10 | Distributions | Normal, Bernoulli, uniform; how data is generated |
| 11 | Permutations and combinations | Counting; foundation for probability |
| 12 | Vectors | One data point = one vector |
| 13 | Matrices | A whole dataset, an image, a network layer |
| 14 | Matrix multiplication | What every neural-network layer computes |
| 15 | Dot products | Similarity, attention, linear models |
| 16 | Eigenvalues and eigenvectors | PCA |
| 17 | Derivatives | How fast error changes |
| 18 | Partial derivatives | Many inputs at once |
| 19 | Gradients | The direction of steepest increase |
| 20 | Chain rule | Backpropagation |
| 21 | Optimization | Choosing the best parameters |
| 22 | Gradient descent | How almost every model is trained |

Every maths topic has: simple explanation, analogy, diagram, solved numerical examples, Python demo and practice questions.

## Phase 0B - Python  ([folder](01_Python/README.md))

Study alongside Phase 0A. Lesson 00 only needs you to be able to run a notebook; its code is explained line by line.

1. Python fundamentals: setup and Jupyter, variables and data types, conditions and loops, functions, lists/tuples/sets/dictionaries, object-oriented programming
2. NumPy
3. Pandas
4. Matplotlib, Seaborn, Plotly
5. Scikit-learn basics
6. Data preprocessing

**Checkpoint 0:** Beginner assessment, part 1.

---

## Phase 1 - Machine Learning  ([folder](02_Machine_Learning/README.md))

1. **Fundamentals:** AI vs ML vs DL, how machines learn, traditional programming vs ML, features and labels, train/validation/test, parameters vs hyperparameters, training vs inference, underfitting/overfitting, bias-variance trade-off
2. **Supervised learning** (one lesson per algorithm, each with the 14-point algorithm breakdown: what, why, problem solved, mechanism, maths, visual, numerical example, from-scratch code, scikit-learn code, pros/cons, when to use, when to avoid, comparison, interview questions): Linear, Multiple Linear and Polynomial Regression; Logistic Regression; KNN; Decision Trees; Random Forest; Extra Trees; SVM; Naive Bayes; Gradient Boosting; AdaBoost; XGBoost; LightGBM; CatBoost
3. **Model evaluation** (start after Linear and Logistic Regression): confusion matrix with TP/TN/FP/FN, accuracy, precision, recall, F1, macro and weighted F1, ROC-AUC, PR-AUC, log loss, cross-validation, stratified sampling, hyperparameter tuning, data leakage, class imbalance
4. **Unsupervised learning:** K-Means, hierarchical clustering, DBSCAN, GMM, PCA, t-SNE, UMAP, association rules, anomaly detection
5. **Semi- and self-supervised learning:** pseudo-labeling, consistency regularization, contrastive learning, representation learning, SimCLR, MoCo, BYOL, DINO/DINOv2 (the last four are revisited after CNNs)
6. **Reinforcement learning:** agent, environment, state, action, reward, policy, value function, Q-learning, DQN, policy gradients, Actor-Critic, PPO

**Checkpoint 1:** Beginner assessment, part 2. Projects unlocked: House Price Prediction, Student Performance Prediction, Spam Detection, Customer Segmentation.

---

## Phase 2 - Deep Learning  ([folder](03_Deep_Learning/README.md))

1. Neural network fundamentals: neurons, perceptrons, weights and biases, forward propagation, MLP
2. Activation functions: Sigmoid, Tanh, ReLU, Leaky ReLU, ELU, GELU, Softmax, with equations and graphs
3. Loss functions: MSE, MAE, binary and categorical cross entropy, hinge, focal, contrastive, triplet
4. Backpropagation, learning rate, epochs, batch size
5. Optimization: SGD, Momentum, RMSProp, Adam, AdamW, LR scheduling, weight decay, gradient clipping, BatchNorm, LayerNorm
6. PyTorch (main framework): tensors, autograd, computational graphs, GPU training, Datasets/DataLoaders, training loops, checkpoints. TensorFlow and Keras overview
7. CNN, RNN, LSTM, GRU
8. Autoencoders, VAEs, GANs, diffusion models
9. Attention and Transformers

**Checkpoint 2:** Intermediate assessment. Projects unlocked: Handwritten Digit Recognition, Image Classification.

---

## Phase 3 - Computer Vision  ([folder](04_Computer_Vision/README.md))

1. **Image fundamentals** (needs only Phase 0): pixels, RGB/grayscale, resolution, channels, bit depth, image tensors, normalisation, resizing, cropping, rotation, interpolation, histograms, RGB/HSV/LAB, convolution, filters, Gaussian blur, Sobel, Canny
2. **OpenCV and traditional CV:** thresholding, morphology, contours, HOG, SIFT, SURF, ORB, optical flow, feature matching, stitching, perspective transforms
3. **CNNs in depth:** convolution, kernels, stride, padding, feature maps, pooling, receptive fields, flattening, FC layers, tensor shapes through every layer
4. **Architectures:** LeNet, AlexNet, VGG, GoogLeNet/Inception, ResNet, DenseNet, MobileNet, EfficientNet, ConvNeXt (innovation, diagram, parameter count, pros, limits, uses)
5. **Image classification:** binary/multiclass/multilabel, transfer learning, fine-tuning vs feature extraction, augmentation, imbalance
6. **Object detection:** classification vs localisation vs detection, boxes, IoU, NMS, anchors, region proposals, R-CNN family, SSD, YOLO family (versions compared from official documentation), RetinaNet, DETR, RT-DETR; a real-time detection app
7. **Segmentation:** semantic/instance/panoptic, masks, IoU, Dice, mIoU, FCN, U-Net, SegNet, DeepLab, Mask R-CNN, SAM, SAM 2
8. **Vision Transformers:** patch and positional embeddings, self-attention and multi-head attention on image tokens, ViT, DeiT, Swin, DINO/DINOv2 and newer versions, CLIP, SigLIP
9. **Video understanding:** action recognition, temporal models
10. **Advanced CV:** self-supervised vision, zero/few-shot, open-vocabulary detection, grounding, retrieval, diffusion generation, pose, depth, 3D vision, NeRF, Gaussian Splatting, VLMs, multimodal learning

**Checkpoint 3:** Advanced assessment. Intermediate projects unlocked; then the Advanced projects.

---

## Phase 4 - Latest AI Research  ([folder](05_Latest_AI_Research/README.md))

Foundation models, large vision models, VLMs, multimodal AI, video foundation models, visual reasoning, world models, self-supervised advances, LoRA/QLoRA, quantization, distillation, pruning, edge AI, efficient inference, test-time adaptation, agentic AI for vision, emerging architectures.

Each research topic answers eight questions: original problem, proposed solution, architecture, comparison with earlier methods, strengths and weaknesses, original paper, official code or docs, and whether it is production-ready or experimental.

**Checkpoint 4:** Final comprehensive examination.

---

## Projects  ([folder](06_Hands_On_Projects/README.md))

| Level | Projects | Ready after |
|-------|----------|-------------|
| Beginner | House Price, Student Performance, Spam Detection, Customer Segmentation, Handwritten Digits, Image Classification | Phase 1 (+ CNNs for the last two) |
| Intermediate | Face Mask Detection, Traffic Signs, Plant Disease, Real-Time Detection, Facial Emotion, Segmentation, Document Classification | Phase 3, lessons 1-7 |
| Advanced | Custom YOLO, Medical Segmentation, ViT Classification, Captioning, VQA, Action Recognition, CLIP Retrieval, Zero-Shot Detection, Multimodal Audio-Video-Text | Phases 3-4 |

## Build order for this repository

1. Foundation: structure, README, roadmap, progress tracker, dependencies. **Done.**
2. Curriculum, one module at a time: research, notes, diagrams, notebook, examples, interview questions, quiz, validation, progress update. **In progress, Phase 0A lesson 00 done.**
3. Projects, each after its prerequisite chapters.
4. Quality assurance: links, formulas, notebooks, images, duplicates.
5. GitHub preparation: clean history, no secrets, no datasets or weights, licences checked.
