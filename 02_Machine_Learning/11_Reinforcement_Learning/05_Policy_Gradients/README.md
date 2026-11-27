# Policy Gradients (REINFORCE)

> **Time:** about 15 minutes · **Notebook:** [open the notebook](05_policy_gradients.ipynb)

## Meaning

Instead of learning values and acting greedily, **policy-gradient** methods learn the **policy itself**: a function (often a network ending in a softmax) that gives the probability of each action. After acting, they increase the probability of actions that led to high returns and decrease it for low returns, by gradient ascent on the expected return.

**REINFORCE** is the simplest: for each action taken, step in the direction of ∇ log π(a | s), scaled by the return that followed. Because returns are noisy, a **baseline** (for example the average return) is subtracted: actions better than usual are pushed up, worse than usual pushed down. The baseline does not change the average direction, but it greatly reduces the noise.

## Why we need it

- Works with continuous actions (a probability distribution over steering angles, for example).
- Can learn random (stochastic) policies, which are sometimes optimal.
- The basis of actor-critic, PPO and RLHF for language models.

## How it works

1. Run the current policy and record actions and rewards.
2. For each action, compute the return G that followed (or the reward, in a one-step task).
3. Compute the advantage: G minus a baseline b.
4. Update θ ← θ + α · (G − b) · ∇ log π(a | s).
5. Repeat with fresh experience from the updated policy.

## Architecture

<!-- visual: ml-policy-gradient -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/11_Reinforcement_Learning/05_Policy_Gradients/) to play, pause, step and change the settings.

**Try this:** three slot machines paying 5.0, 5.5 and 6.0 on average, with lots of noise. With a baseline, 20 runs end with π(best arm) at 68.7% on average and a spread of only 4.6% between runs. Turn the baseline off: the average is similar (70.6%) but the spread triples to 14.9%, so individual runs are far less predictable. Raise the learning rate to see both speed up and get noisier.

## Input → output

| Input | Output |
|---|---|
| Experience: states, actions taken and the returns that followed | Updated policy parameters: higher probabilities for actions that did better than the baseline |

## Formula

$$
\nabla_\theta J(\theta) = \mathbb{E}\big[(G_t - b)\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\big]
$$

- $J(\theta)$: expected return of the policy
- $\pi_\theta(a \mid s)$: probability of action a in state s
- $G_t$: return after time t
- $b$: baseline, for example the average return

## When to use it

- Continuous or very many actions, or when a random policy is useful.
- As the base for actor-critic and PPO (next lesson), which are more efficient.
- Plain REINFORCE is rarely used alone on hard tasks: it is very noisy and needs many samples.

## Example

On the three-armed bandit (code below), REINFORCE with a learning rate of 0.05, 8 pulls per update and 120 updates ends, over 20 runs, with π(best arm) at 60.4% on average without a baseline (spread 18.7%, worst run 14.3%, so one run favoured a worse arm) and 67.2% with a baseline (spread 5.8%, worst run 50.1%). Measured directly at the start, the single-sample gradient for the best arm averages about 0.2 either way (0.202 without, 0.176 with a baseline, the same within noise), but its standard deviation falls from 2.902 to 0.952.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Learns the policy directly | Very high variance (noisy) |
| Works with continuous actions | Needs many samples |
| Simple, unbiased gradient estimate | Each batch is used once (on-policy) |

## Common mistakes

- Leaving out the baseline when rewards are all positive.
- Re-using old data as if it came from the current policy.
- A learning rate so large that the policy jumps to one action too early and stops exploring.

## Python implementation

```python
import numpy as np

MEANS = np.array([5.0, 5.5, 6.0])          # three slot machines; arm C pays most on average
def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

def reinforce(baseline, lr=0.05, updates=120, batch=8, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros(3)                     # policy: softmax(theta), starts at 1/3 each
    avg_reward = 0.0
    for t in range(updates):
        pi = softmax(theta)
        grad = np.zeros(3)
        for _ in range(batch):
            a = rng.choice(3, p=pi)
            r = MEANS[a] + rng.normal(0, 2)
            b = avg_reward if baseline else 0.0
            grad += (r - b) * (np.eye(3)[a] - pi)      # (reward - baseline) * grad log pi(a)
            avg_reward += 0.05 * (r - avg_reward)       # running average of rewards = baseline
        theta += lr * grad / batch
    return softmax(theta)[2]

for baseline in [False, True]:
    final = np.array([reinforce(baseline, seed=s) for s in range(20)])
    print(f"baseline {str(baseline):5s}: pi(best arm) after 120 updates: mean {final.mean():.1%}, spread (std) {final.std():.1%}, worst run {final.min():.1%}")

rng = np.random.default_rng(0); pi = softmax(np.zeros(3)); g = {False: [], True: []}
for _ in range(5000):
    a = rng.choice(3, p=pi); r = MEANS[a] + rng.normal(0, 2)
    for b in [False, True]:
        g[b].append(((r - (MEANS @ pi if b else 0)) * (np.eye(3)[a] - pi))[2])
print(f"one-sample gradient for arm C at the start: mean {np.mean(g[False]):.3f} (no baseline) vs {np.mean(g[True]):.3f} (baseline)")
print(f"                                             std  {np.std(g[False]):.3f} (no baseline) vs {np.std(g[True]):.3f} (baseline)")
```

Output:

```text
baseline False: pi(best arm) after 120 updates: mean 60.4%, spread (std) 18.7%, worst run 14.3%
baseline True : pi(best arm) after 120 updates: mean 67.2%, spread (std) 5.8%, worst run 50.1%
one-sample gradient for arm C at the start: mean 0.202 (no baseline) vs 0.176 (baseline)
                                             std  2.902 (no baseline) vs 0.952 (baseline)
```

## Quick questions

### Interview questions

**Q1. Why does subtracting a baseline not bias the gradient?**
The expected value of b · ∇ log π(a) is b times the gradient of the sum of probabilities, which is the gradient of 1, i.e. zero. So the average direction is unchanged; only the noise changes.

**Q2. What does ∇ log π(a | s) point towards?**
The direction in parameter space that makes action a more likely in state s.

**Q3. Why are policy gradients on-policy?**
The gradient formula assumes the actions were drawn from the current policy. Data from an older policy needs a correction (importance ratio), which PPO handles carefully.

### Check yourself

**1.** REINFORCE increases the probability of actions...
(a) that were taken most often (b) in proportion to (return − baseline) (c) at random (d) that had the lowest return

**2.** The baseline mainly reduces...
(a) the bias (b) the variance (noise) of the gradient (c) the number of actions (d) the discount

**3.** Policy gradients are especially useful for...
(a) continuous actions (b) only tables (c) sorting data (d) supervised regression

<details>
<summary><b>Answers</b></summary>

1. **(b) in proportion to (return − baseline).** Better-than-usual actions go up.
2. **(b) the variance (noise) of the gradient.** The average direction stays the same.
3. **(a) continuous actions.** The policy can output a continuous distribution.

</details>

---

Previous: [Deep Q-Networks (DQN)](../04_Deep_Q_Networks/README.md) · Next: [Actor-Critic and PPO](../06_Actor_Critic_and_PPO/README.md)
