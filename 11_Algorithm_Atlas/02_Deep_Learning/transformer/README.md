# Transformer and Self-Attention

**Every token looks at every other token and takes a weighted mix of them. No recurrence, all steps in parallel.**

<!-- visual: attention -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised / self-supervised · sequences, images | sequence of vectors → sequence of vectors | query, key, value and feed-forward weights per layer |

## How it works

1. Turn each token into a vector and add position information.
2. Make a query, key and value for every token (three weight matrices).
3. Scores = query · key / √d; softmax turns each row into weights summing to 1.
4. Output = weighted sum of values, then a small feed-forward network. Stack many such layers.

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Language, code, speech; images as patches (ViT) | Small data with no pretrained model |
| Large data and GPUs (all positions computed at once) | Very long inputs on small hardware (cost grows with length²) |

## Try it

```python
import torch

torch.manual_seed(0)
tokens = ["the", "cat", "sat", "on", "the", "mat"]
d = 8
X = torch.randn(len(tokens), d)                        # one vector per token
Wq, Wk, Wv = (torch.randn(d, d) / d ** 0.5 for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
weights = torch.softmax(Q @ K.T / d ** 0.5, dim=-1)   # 6 x 6: who looks at whom
out = weights @ V                                     # new vector per token
print("weights row for 'cat':", [round(v, 2) for v in weights[1].tolist()])
print("each row sums to:", [round(v, 2) for v in weights.sum(-1).tolist()])
print("output shape:", tuple(out.shape))
```

```text
weights row for 'cat': [0.21, 0.16, 0.08, 0.14, 0.11, 0.3]
each row sums to: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
output shape: (6, 8)
```

## Watch out

- Attention alone ignores word order; positions must be added.
- The weights above come from random vectors, so they show the mechanics, not meaning.

**Related:** [Recurrent Neural Network (RNN)](../rnn/README.md) · [Long Short-Term Memory (LSTM)](../lstm/README.md) · [Convolutional Neural Network (CNN)](../cnn/README.md)

[All algorithms](../../README.md)
