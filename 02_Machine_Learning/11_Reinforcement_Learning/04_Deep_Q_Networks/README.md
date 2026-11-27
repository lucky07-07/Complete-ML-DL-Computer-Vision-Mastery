# Deep Q-Networks (DQN)

> **Time:** about 17 minutes · **Notebook:** [open the notebook](04_deep_q_networks.ipynb)

## Meaning

A Q-table needs one row per state, which is impossible when the state is a position on a continuous line, a set of sensor readings or a screen of pixels. A **deep Q-network (DQN)** replaces the table with a **neural network** that takes the state and outputs one Q-value per action. It is trained to match the same target as Q-learning.

Training a network on its own moving targets is unstable, so DQN adds two tricks:

- **Experience replay:** store every transition in a **buffer** and train on random mini-batches from it. This breaks the correlation between consecutive steps and reuses old experience.
- **Target network:** compute targets with a frozen copy of the network that is updated only every few hundred steps, so the target does not move with every update.

## Why we need it

- Handles large or continuous state spaces where a table is impossible.
- Generalises: similar states get similar values without visiting each one.
- DQN was the first method to learn many Atari games from pixels.

## How it works

1. Act ε-greedily using the network's Q-values; store (s, a, r, s', done) in the replay buffer.
2. Sample a random mini-batch from the buffer.
3. Targets: y = r + γ · max Q_target(s', a') (just r if done).
4. Train the network to reduce (Q(s, a) − y)² on the batch.
5. Every C steps, copy the network's weights into the target network.

## Architecture

<!-- visual: ml-dqn -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/11_Reinforcement_Learning/04_Deep_Q_Networks/) to play, pause, step and change the settings.

**Try this:** a continuous corridor with +0.3 at the left end and +1 at the right. With replay and a target network, the learned Q-curves make the agent go right from 90.2% of positions and the average return over the last 20 episodes is 0.430. Turn the target network off: 0.411. Turn replay off (learn only from the latest step): only 43.9% of positions go right and the return drops to 0.216.

## Input → output

| Input | Output |
|---|---|
| A state vector (numbers, or pixels) | One Q-value per action; the agent takes the largest |

## Formula

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s') \sim \text{buffer}}\Big[\big(r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a)\big)^2\Big]
$$

- $\theta$: the network's weights
- $\theta^-$: the target network's (frozen) weights
- $\text{buffer}$: the replay memory of past transitions

## When to use it

- Discrete actions with a large or continuous state (sensors, images).
- Enough interaction to fill a replay buffer.
- For continuous actions (steering angles, torques) use policy-gradient or actor-critic methods instead.

## Example

On a continuous corridor (code below): the +1 exit is on the right and the +0.3 exit on the left, with γ = 0.8. For steps of exactly 0.1, the best policy is to go left only when x is below about 0.23. Averaged over 3 seeds, a DQN with replay and a target network agrees with that policy at 92% of positions; with replay but no target network, 91%; without replay, 82% (with a target network) and 77% (with neither). The returns while learning are all similar (0.42 to 0.44), because the right exit is the best choice in most places, so the difference shows in the policy, not the score.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Scales Q-learning to big state spaces | Only discrete actions |
| Replay reuses experience efficiently | Many hyperparameters; training can be unstable |
| Well understood, many improvements (Double, Dueling, Prioritised) | Overestimates Q-values (fixed by Double DQN) |

## Common mistakes

- Training only on the latest transition (correlated data, forgetting).
- Computing the target with the same network being updated.
- Judging only by the return, which can hide a poor policy in rarely visited states.

## Python implementation

```python
import numpy as np, torch, torch.nn as nn, random
from collections import deque

class Corridor:
    """Position x in [0, 1]. Actions: 0 = left, 1 = right (step 0.1 with noise).
    Reaching x <= 0 gives +0.3, reaching x >= 1 gives +1."""
    def __init__(self, rng): self.rng = rng
    def reset(self):
        self.x = self.rng.uniform(0.05, 0.95); self.t = 0
        return np.array([self.x], dtype=np.float32)
    def step(self, a):
        self.x += (0.1 if a == 1 else -0.1) + self.rng.normal(0, 0.03); self.t += 1
        if self.x <= 0: return np.array([0.0], np.float32), 0.3, True
        if self.x >= 1: return np.array([1.0], np.float32), 1.0, True
        return np.array([self.x], np.float32), 0.0, self.t >= 50

def make_net():
    return nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

def train_dqn(replay=True, target=True, episodes=200, gamma=0.8, seed=0):
    torch.manual_seed(seed); random.seed(seed); rng = np.random.default_rng(seed)
    env, q = Corridor(rng), make_net()
    q_target = make_net(); q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    buffer = deque(maxlen=2000); returns = []; updates = 0
    for ep in range(episodes):
        s, done, G, disc = env.reset(), False, 0.0, 1.0
        eps = max(0.05, 1 - ep / 100)                               # explore a lot at first
        while not done:
            with torch.no_grad():
                a = int(rng.integers(2)) if rng.random() < eps else int(q(torch.tensor(s)).argmax())
            s2, r, done = env.step(a)
            buffer.append((s, a, r, s2, done)); G += disc * r; disc *= gamma; s = s2
            batch = random.sample(buffer, min(32, len(buffer))) if replay else [buffer[-1]]
            S, A, R, S2, D = map(lambda z: torch.tensor(np.array(z), dtype=torch.float32), zip(*batch))
            with torch.no_grad():
                y = R + gamma * (q_target if target else q)(S2).max(1).values * (1 - D)
            pred = q(S).gather(1, A.long().unsqueeze(1)).squeeze(1)
            loss = ((pred - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); updates += 1
            if target and updates % 100 == 0: q_target.load_state_dict(q.state_dict())
        returns.append(G)
    xs = torch.linspace(0.01, 0.99, 99).unsqueeze(1)
    best = (xs.squeeze(1) > 0.23).long()          # optimal (for steps of exactly 0.1): left below x = 0.23
    with torch.no_grad():
        agree = (q(xs).argmax(1) == best).float().mean().item()
    return np.mean(returns[-50:]), agree

for replay, target in [(True, True), (True, False), (False, True), (False, False)]:
    res = [train_dqn(replay, target, seed=s) for s in range(3)]
    print(f"replay {str(replay):5s} target {str(target):5s}: avg return (last 50) {np.mean([r[0] for r in res]):.3f}, "
          f"agrees with the optimal policy {np.mean([r[1] for r in res]):.0%}")
```

Output:

```text
replay True  target True : avg return (last 50) 0.423, agrees with the optimal policy 92%
replay True  target False: avg return (last 50) 0.418, agrees with the optimal policy 91%
replay False target True : avg return (last 50) 0.436, agrees with the optimal policy 82%
replay False target False: avg return (last 50) 0.439, agrees with the optimal policy 77%
```

## Quick questions

### Interview questions

**Q1. Why does DQN need experience replay?**
Consecutive steps are highly correlated, and training on them in order makes the network chase the latest situation and forget others. Random mini-batches from a buffer look more like independent data and reuse each experience many times.

**Q2. What problem does the target network solve?**
With one network, every update also moves the target, so the network chases a moving goal and can diverge. A frozen copy keeps targets still for a while.

**Q3. What is Double DQN?**
It chooses the best next action with the online network but evaluates it with the target network, reducing the overestimation caused by taking a max over noisy estimates.

### Check yourself

**1.** A DQN outputs...
(a) one probability per action (b) one Q-value per action (c) the next state (d) the reward

**2.** Experience replay trains on...
(a) only the last transition (b) random mini-batches of stored transitions (c) expert demonstrations only (d) the test set

**3.** The target network is updated...
(a) every step by gradient descent (b) by copying the main network every C steps (c) never (d) by a human

<details>
<summary><b>Answers</b></summary>

1. **(b) one Q-value per action.** It replaces the Q-table.
2. **(b) random mini-batches of stored transitions.** That breaks correlations.
3. **(b) by copying the main network every C steps.** It stays frozen between copies.

</details>

---

Previous: [Q-Learning and SARSA](../03_Q_Learning/README.md) · Next: [Policy Gradients (REINFORCE)](../05_Policy_Gradients/README.md)
