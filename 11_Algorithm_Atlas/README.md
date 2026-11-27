# Algorithm Atlas

One page per algorithm: what it does, how, the formula, and a visual you can play with (on the [website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/11_Algorithm_Atlas/)). Full lessons go deeper later.

## Machine Learning

| Algorithm | Family | In one line |
|---|---|---|
| [Linear Regression](01_Machine_Learning/linear_regression/README.md) | Supervised | Best straight line through the data |
| [Logistic Regression](01_Machine_Learning/logistic_regression/README.md) | Supervised | Weighted sum → sigmoid → probability |
| [k-Nearest Neighbours](01_Machine_Learning/knn/README.md) | Supervised | Majority vote of the closest examples |
| [Naive Bayes](01_Machine_Learning/naive_bayes/README.md) | Supervised | Prior × likelihood, features assumed independent |
| [Decision Tree](01_Machine_Learning/decision_tree/README.md) | Supervised | A flowchart of yes/no questions |
| [Random Forest](01_Machine_Learning/random_forest/README.md) | Supervised | Many randomised trees vote |
| [Gradient Boosting](01_Machine_Learning/gradient_boosting/README.md) | Supervised | Each small tree fixes the last one's errors |
| [Support Vector Machine](01_Machine_Learning/svm/README.md) | Supervised | Widest empty street between classes |
| [K-Means](01_Machine_Learning/k_means/README.md) | Unsupervised | K centres, assign and average, repeat |
| [PCA](01_Machine_Learning/pca/README.md) | Unsupervised | Keep the directions with the most spread |

## Deep Learning

| Algorithm | Family | In one line |
|---|---|---|
| [Perceptron](02_Deep_Learning/perceptron/README.md) | Supervised | One neuron; move the line after each mistake |
| [Neural Network (MLP)](02_Deep_Learning/neural_network/README.md) | Supervised | Layers of weighted sums + bends, trained by backprop |
| [Activation Functions](02_Deep_Learning/activation_functions/README.md) | Building block | The bend that makes depth useful |
| [Optimizers](02_Deep_Learning/optimizers/README.md) | Training | SGD, Momentum, Adam: gradient → update |
| [CNN](02_Deep_Learning/cnn/README.md) | Supervised | Small learned filters slide over the image |
| [RNN](02_Deep_Learning/rnn/README.md) | Supervised | Reads a sequence step by step with a memory |
| [LSTM](02_Deep_Learning/lstm/README.md) | Supervised | RNN plus gates and a memory lane |
| [Autoencoder](02_Deep_Learning/autoencoder/README.md) | Unsupervised | Squeeze to a few numbers, then rebuild |
| [Transformer](02_Deep_Learning/transformer/README.md) | Supervised / self-supervised | Every token attends to every token |
| [Diffusion Model](02_Deep_Learning/diffusion/README.md) | Generative | Learn to remove noise, then create from noise |

**Next batches:** computer vision (detection to segmentation) and training techniques (regularisation, cross-validation).
