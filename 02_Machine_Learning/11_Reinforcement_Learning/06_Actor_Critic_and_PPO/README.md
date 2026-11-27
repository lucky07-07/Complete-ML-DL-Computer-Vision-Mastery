# Actor-Critic and PPO

> **Time:** about 17 minutes · **Notebook:** [open the notebook](06_actor_critic_and_ppo.ipynb)

## Meaning

An **actor-critic** method has two parts:

- The **actor** is the policy, which chooses actions.
- The **critic** learns a value function and judges each action by its **advantage**: how much better it turned out than the critic expected.

Using the advantage instead of the raw return gives a much less noisy gradient.

**PPO (proximal policy optimisation)** makes actor-critic more sample-efficient and stable. It reuses each batch of experience for several gradient steps. To stop the policy from changing too much, it looks at the **ratio** r = (new probability of action a) ÷ (old probability of a) and **clips** it to the range [1 − ε, 1 + ε]. Once an action's probability has moved more than ε in the helpful direction, that sample stops pushing. PPO is the default algorithm in many RL libraries and was used to fine-tune ChatGPT-style models with human feedback.

## Why we need it

- The critic lowers the variance of policy gradients.
- Several epochs per batch use experience more efficiently than REINFORCE.
- Clipping prevents destructive, oversized updates, with a very simple rule.

## How it works

1. Collect a batch of experience with the current policy (store each action's probability at that moment).
2. The critic estimates values; compute advantages (often normalised to mean 0, std 1).
3. For several epochs: compute the ratio r = (new probability of a) ÷ (old probability of a) and the objective min(r·A, clip(r, 1−ε, 1+ε)·A); take gradient steps.
4. Update the critic towards the observed returns.
5. Repeat with a new batch.

## Architecture

<!-- visual: ml-ppo -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/11_Reinforcement_Learning/06_Actor_Critic_and_PPO/) to play, pause, step and change the settings.

**Try this:** the left panels show the clipped objective. For a good action (A > 0) it stops rewarding the ratio beyond 1 + ε; for a bad action (A < 0) it stops below 1 − ε. On the right, each policy update's size (KL divergence) is plotted on a log scale. Without clipping, the very first update has KL 1.999 and the largest 6.312: the policy lurches. With PPO (ε 0.2) they are 0.041 and 0.145. Both end at nearly the same policy (99.9% vs 99.4% on the best arm).

## Input → output

| Input | Output |
|---|---|
| A batch of experience: states, actions, old probabilities, rewards | An updated policy (actor) and value function (critic), with each policy update kept small |

## Formula

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[\min\big(r_t(\theta) A_t,\ \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon)\,A_t\big)\Big], \quad r_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

- $A_t$: advantage: how much better than the critic expected
- $r_t(\theta)$: probability ratio between the new and the old policy
- $\varepsilon$: clip range, typically 0.1 to 0.3

## When to use it

- A strong default for most RL problems, with discrete or continuous actions.
- When stability matters more than squeezing out sample efficiency.
- Fine-tuning language models from human or AI feedback (RLHF).

## Example

On the three-armed bandit (code below), each update uses a batch of 16 pulls for 10 epochs with a large learning rate, and the critic is a running estimate of the expected reward. Over 20 runs without clipping, the first update has an average KL of 0.214 and the largest update 0.741; with PPO's clip (ε = 0.2) they are 0.020 and 0.039. Both end with the best arm at about 96% on average (96.4% vs 96.5%), but the worst run without clipping ends at 64.5%, against 87.7% with PPO.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Stable and robust to hyperparameters | Still on-policy: needs fresh data regularly |
| Reuses each batch for several epochs | Less sample-efficient than off-policy methods like SAC |
| Simple to implement; works for discrete and continuous actions | Many implementation details matter (advantage normalisation, clipping, entropy bonus) |

## Common mistakes

- Forgetting to store the old action probabilities at collection time.
- Too many epochs or too large a learning rate, so the ratio leaves the clip range for most samples.
- Not normalising advantages, which makes the step size depend on the reward scale.

## Python implementation

```python
import numpy as np

MEANS = np.array([5.0, 5.5, 6.0])
def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()
def kl(p, q): return float(np.sum(p * np.log(p / q)))      # how far the policy moved

def train(clip, eps=0.2, lr=0.5, updates=60, batch=16, epochs=10, seed=0):
    rng = np.random.default_rng(seed)
    theta, value = np.zeros(3), 0.0                # actor (policy) and critic (one number: expected reward)
    kls = []
    for t in range(updates):
        old = softmax(theta)
        acts = rng.choice(3, size=batch, p=old)
        rews = MEANS[acts] + rng.normal(0, 2, batch)
        adv = rews - value                         # critic: how much better than expected
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        value += 0.1 * (rews.mean() - value)
        for _ in range(epochs):                    # several passes over the same batch
            pi = softmax(theta); grad = np.zeros(3)
            for a, A in zip(acts, adv):
                ratio = pi[a] / old[a]
                if clip and ((A > 0 and ratio > 1 + eps) or (A < 0 and ratio < 1 - eps)):
                    continue                       # clipped: this sample gives no more push
                grad += A * ratio * (np.eye(3)[a] - pi)
            theta += lr * grad / batch
        kls.append(kl(old, softmax(theta)))
    return softmax(theta)[2], kls

for clip in [False, True]:
    res = [train(clip, seed=s) for s in range(20)]
    first = np.mean([r[1][0] for r in res]); largest = np.mean([max(r[1]) for r in res])
    final = np.array([r[0] for r in res])
    print(f"{'PPO (clip 0.2)' if clip else 'no clipping':15s} first update KL {first:.3f}, largest update KL {largest:.3f}, "
          f"final pi(best) mean {final.mean():.1%}, worst run {final.min():.1%}")
```

Output:

```text
no clipping     first update KL 0.214, largest update KL 0.741, final pi(best) mean 96.4%, worst run 64.5%
PPO (clip 0.2)  first update KL 0.020, largest update KL 0.039, final pi(best) mean 96.5%, worst run 87.7%
```

## Quick questions

### Interview questions

**Q1. What does the critic add to policy gradients?**
A learned estimate of the expected return, so each action is judged by its advantage (better or worse than expected), which lowers the variance.

**Q2. Why does PPO clip the probability ratio?**
Reusing a batch for many steps can move the policy far from the one that collected the data, where the gradient estimate is no longer reliable. Clipping removes the incentive to move further than ε per batch.

**Q3. How does PPO relate to TRPO?**
TRPO enforces a hard KL-divergence limit on each update with a complex second-order method; PPO gets a similar effect with the simple clipped objective and ordinary gradient steps.

### Check yourself

**1.** In actor-critic, the critic...
(a) chooses the actions (b) estimates values to judge actions (c) generates the environment (d) clips gradients

**2.** PPO's ratio r is...
(a) new probability / old probability of the action (b) reward / return (c) critic / actor (d) ε / γ

**3.** For a good action, PPO stops increasing the objective when the ratio exceeds...
(a) 1 − ε (b) 1 + ε (c) 0 (d) γ

<details>
<summary><b>Answers</b></summary>

1. **(b) estimates values to judge actions.** The actor acts; the critic evaluates.
2. **(a) new probability / old probability of the action.** It measures how much the policy changed for that action.
3. **(b) 1 + ε.** Beyond 1 + ε the sample gives no more push.

</details>

---

Previous: [Policy Gradients (REINFORCE)](../05_Policy_Gradients/README.md)
