# Deep Learning algorithms

| Algorithm | In one line |
|---|---|
| [Perceptron](perceptron/README.md) | The first neural network: one neuron that draws a straight line and moves it after every mistake. |
| [Neural Network (MLP) and Backpropagation](neural_network/README.md) | Layers of neurons, each a weighted sum plus a bend, trained by sending the error backwards. |
| [Activation Functions](activation_functions/README.md) | The bend after each weighted sum. Without it, a deep network collapses into one straight line. |
| [Optimizers: SGD, Momentum, Adam](optimizers/README.md) | The rule that turns a gradient into a weight update. Same gradient, different paths downhill. |
| [Convolutional Neural Network (CNN)](cnn/README.md) | Slides small learned filters over an image, so the same pattern detector works everywhere in the picture. |
| [Recurrent Neural Network (RNN)](rnn/README.md) | Reads a sequence one step at a time, carrying a hidden state as its memory. |
| [Long Short-Term Memory (LSTM)](lstm/README.md) | An RNN with a separate memory lane and gates that decide what to forget, write and read. |
| [Autoencoder](autoencoder/README.md) | Squeezes the input into a few numbers, then rebuilds it. What survives the squeeze is a compact summary. |
| [Transformer and Self-Attention](transformer/README.md) | Every token looks at every other token and takes a weighted mix of them. No recurrence, all steps in parallel. |
| [Diffusion Model](diffusion/README.md) | Learns to remove noise step by step, so it can turn pure noise into a brand-new picture. |

[All algorithms](../README.md)
