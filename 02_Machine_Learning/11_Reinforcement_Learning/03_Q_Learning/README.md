# Q-Learning and SARSA

> **Time:** about 16 minutes · **Notebook:** [open the notebook](03_q_learning.ipynb)

## Meaning

Usually we do **not** know the transition probabilities. **Q-learning** learns from experience instead. It keeps a table Q(s, a): the expected return of taking action a in state s and acting well afterwards. After every step it nudges Q(s, a) towards a **target**: the reward received plus γ times the best Q-value of the next state (**temporal-difference learning**).

To learn, the agent must sometimes try actions that look worse: with an **ε-greedy** policy it acts randomly with probability ε and greedily otherwise (**exploration vs exploitation**).

**SARSA** is the same, except the target uses the action the agent will **actually take** next (which may be random), not the best one. Q-learning learns the best policy as if it never explored (**off-policy**); SARSA learns the value of the policy it is actually following, exploration included (**on-policy**), so it learns to stay away from danger.

## Why we need it

- Needs no model of the environment, only experience.
- Provably finds the optimal action values in small problems (with enough exploration).
- The idea behind DQN and much of modern RL.

## How it works

1. Start with Q(s, a) = 0 everywhere.
2. In state s, pick action a ε-greedily; observe reward r and next state s'.
3. Q-learning target: r + γ max over a' of Q(s', a'). SARSA target: r + γ Q(s', a'), with a' the action actually chosen next.
4. Update Q(s, a) ← Q(s, a) + α (target − Q(s, a)).
5. Repeat for many episodes; the greedy policy takes the best Q in each state.

## Architecture

<!-- visual: ml-q-learning -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/11_Reinforcement_Learning/03_Q_Learning/) to play, pause, step and change the settings.

**Try this:** the cliff-walking task. Q-learning's greedy route hugs the cliff edge (11 steps); SARSA takes a longer, safer route (15 steps). But while learning with ε = 0.1, Q-learning keeps falling off when it explores, averaging −49.4 per episode over the last 20, versus −27.1 for SARSA. Set ε to 0: both stop exploring, take the same path and score −11.

## Input → output

| Input | Output |
|---|---|
| Experience: (state, action, reward, next state) one step at a time | A table of action values Q(s, a) and the greedy policy from it |

## Formula

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]
$$

- $Q(s,a)$: estimated return of action a in state s
- $\alpha$: learning rate
- $r + \gamma \max_{a'} Q(s',a')$: the TD target (SARSA uses Q(s', a') of the action actually taken)
- $\varepsilon$: probability of a random action while learning

## When to use it

- The model is unknown but you can interact with the environment many times.
- States and actions are few enough for a table (otherwise use DQN).
- SARSA when mistakes during learning are costly; Q-learning when only the final policy matters.

## Example

On the classic 4×12 cliff walk (code below; falling off costs −100 and sends you back to the start), after 1,000 episodes with ε = 0.1, Q-learning's greedy route is the 13-step path right along the cliff edge, and SARSA's is a 17-step path along the top row. While learning, SARSA averages −21.8 per episode over the last 100, Q-learning −48.5, because Q-learning's exploratory moves near the edge often fall off.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| No model needed | A table cannot handle large or continuous state spaces |
| Simple update rule | Needs many episodes |
| Q-learning converges to the optimal values in small problems | Sensitive to α and ε |

## Common mistakes

- Never exploring (ε = 0 from the start): the agent can get stuck on its first idea.
- Judging Q-learning by its returns during training, which include exploration.
- Updating terminal states with a bootstrap term (the target is just r).

## Python implementation

```python
import numpy as np

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]

def step(s, a):
    r = min(max(s[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s[1] + MOVES[a][1], 0), COLS - 1)
    if r == 3 and 0 < c < 11: return START, -100, False      # fell off the cliff: back to start
    return (r, c), -1, (r, c) == GOAL

def train(method, episodes=1000, alpha=0.2, gamma=1.0, eps=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))
    act = lambda s: rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))   # epsilon-greedy
    totals = []
    for _ in range(episodes):
        s, total = START, 0
        a = act(s)
        for t in range(1000):
            s2, r, done = step(s, a)
            a2 = act(s2)
            if done: target = r
            elif method == "Q-learning": target = r + gamma * Q[s2].max()     # best next action
            else: target = r + gamma * Q[s2][a2]                               # action actually taken
            Q[s][a] += alpha * (target - Q[s][a])
            s, a, total = s2, a2, total + r
            if done: break
        totals.append(total)
    return Q, np.array(totals)

def greedy_path(Q):
    s, path = START, [START]
    for _ in range(50):
        s, _, done = step(s, int(np.argmax(Q[s])))
        path.append(s)
        if done: break
    return path

def draw(path):
    grid = [["." for _ in range(COLS)] for _ in range(ROWS)]
    for c in range(1, 11): grid[3][c] = "C"
    for r, c in path: grid[r][c] = "*"
    return "\n".join(" ".join(row) for row in grid)

for method in ["Q-learning", "SARSA"]:
    Q, totals = train(method)
    path = greedy_path(Q)
    print(f"{method}: greedy route {len(path) - 1} steps, average reward per episode while learning (last 100): {totals[-100:].mean():.1f}")
    print(draw(path))
```

Output:

```text
Q-learning: greedy route 13 steps, average reward per episode while learning (last 100): -48.5
. . . . . . . . . . . .
. . . . . . . . . . . .
* * * * * * * * * * * *
* C C C C C C C C C C *
SARSA: greedy route 17 steps, average reward per episode while learning (last 100): -21.8
* * * * * * * * * * * *
* . . . . . . . . . . *
* . . . . . . . . . . *
* C C C C C C C C C C *
```

## Quick questions

### Interview questions

**Q1. Why is Q-learning called off-policy?**
Its target uses the best next action, so it learns the value of the greedy policy even though it behaves ε-greedily. SARSA's target uses the action actually taken, so it learns the value of the behaviour policy (on-policy).

**Q2. Why does SARSA choose the safer path on the cliff?**
Its values include the chance of a random exploratory step; next to the cliff, that chance means a −100, so cells along the edge get low values.

**Q3. What is the exploration–exploitation trade-off?**
Exploiting uses current knowledge to get reward now; exploring tries other actions to find better ones. Too little exploration can miss the best policy; too much wastes reward.

### Check yourself

**1.** The Q-learning target is...
(a) r only (b) r + γ · max Q(s', a') (c) r + γ · Q(s', a') of a random a' (d) the final return of the episode

**2.** ε-greedy means...
(a) always take the best action (b) take a random action with probability ε, otherwise the best (c) take the worst action (d) never repeat an action

**3.** On the cliff walk, SARSA's route is...
(a) shorter and riskier (b) longer and safer (c) identical to Q-learning's (d) random

<details>
<summary><b>Answers</b></summary>

1. **(b) r + γ · max Q(s', a').** It bootstraps from the best next action.
2. **(b) take a random action with probability ε, otherwise the best.** That is how it explores.
3. **(b) longer and safer.** It accounts for its own exploration.

</details>

---

Previous: [Markov Decision Processes and Value Iteration](../02_Value_Iteration/README.md) · Next: [Deep Q-Networks (DQN)](../04_Deep_Q_Networks/README.md)
