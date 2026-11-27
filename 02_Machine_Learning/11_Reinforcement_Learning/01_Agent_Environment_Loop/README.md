# The Agent-Environment Loop

> **Time:** about 13 minutes · **Notebook:** [open the notebook](01_agent_environment_loop.ipynb)

## Meaning

**Reinforcement learning (RL)** is learning what to do from rewards, without being told the right answer. An **agent** looks at the **state** of its **environment**, picks an **action**, and the environment answers with a **reward** (a number, good or bad) and a new state. The rule the agent uses to pick actions is its **policy**. The goal is to collect as much reward as possible over time, measured by the **return**: the sum of rewards, with later rewards counted a little less (multiplied by a **discount** γ per step).

*Analogy:* training a dog. Nobody shows it the exact movements; it tries things and learns from the treats (rewards) which behaviour pays off, including behaviour that pays off only a few steps later.

## Why we need it

- Many problems are sequences of decisions where the right answer is not known, only how good the outcome was: games, robots, recommendations, traffic lights.
- Actions change what the agent sees next, which ordinary supervised learning does not handle.
- It is the framework behind game-playing agents and the fine-tuning of language models with human feedback (RLHF).

## How it works

1. The environment gives the starting state.
2. The agent's policy picks an action.
3. The environment returns a reward and the next state, and says if the episode is over.
4. Add the reward to the return (discounted by γ per step) and repeat until the episode ends.
5. Learning algorithms (next lessons) change the policy to get a higher return on average.

## Architecture

<!-- visual: ml-rl-loop -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/11_Reinforcement_Learning/01_Agent_Environment_Loop/) to play, pause, step and change the settings.

**Try this:** with the good (planned) policy the agent reaches the +1 treasure at step 11; each step costs a little, and with γ = 0.9 the return is 0.088. Switch to the random policy: after 59 steps it is still wandering, with a return of −0.399. Lower γ and see how much less the distant treasure is worth.

## Input → output

| Input | Output |
|---|---|
| A state from the environment | An action; then the environment returns a reward and the next state |

## Formula

$$
G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}
$$

- $G_t$: the return from time t
- $r$: a reward
- $\gamma$: discount factor between 0 and 1: how much the future counts

## When to use it

- Decisions in sequence, where actions affect future situations.
- Feedback is a reward, not a correct label.
- You can simulate the environment or safely collect lots of experience; if a fixed dataset of correct answers exists, supervised learning is simpler.

## Example

In a 4×4 grid (code below), the agent starts top-left, the treasure (+1) is bottom-right, a pit (−1) is in the second row, and each move costs 0.04. The policy *go down, then right* reaches the treasure in 6 steps with a return of 0.427 (γ = 0.9). A random policy, over 1,000 episodes, averages −0.509: it falls into the pit 781 times, finds the treasure 182 times and runs out of time 37 times.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Learns from rewards alone | Needs a lot of experience |
| Handles delayed consequences | Designing the reward is hard |
| Very general framework | Learning can be unstable |

## Common mistakes

- Rewards that can be gamed (the agent finds a loophole instead of solving the task).
- Forgetting the discount: a γ close to 1 values the far future, a small γ makes the agent short-sighted.
- Judging a policy from one episode; returns are random, so average many.

## Python implementation

```python
import numpy as np

class GridWorld:
    """4x4 grid. Start top-left, treasure (+1) bottom-right, a pit (-1) at (1,2). Each move costs 0.04."""
    moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}      # up, right, down, left
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
    def reset(self):
        self.pos = (0, 0)
        return self.pos
    def step(self, action):
        dr, dc = self.moves[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= r < 4 and 0 <= c < 4:                            # walls: stay in place
            self.pos = (r, c)
        if self.pos == (3, 3): return self.pos, 1.0, True
        if self.pos == (1, 2): return self.pos, -1.0, True
        return self.pos, -0.04, False

def run_episode(env, policy, gamma=0.9, max_steps=50):
    state, G, discount = env.reset(), 0.0, 1.0
    for steps in range(1, max_steps + 1):
        state, reward, done = env.step(policy(state))           # the loop: action in, reward + state out
        G += discount * reward
        discount *= gamma
        if done: break
    return G, steps, state

env = GridWorld(seed=0)
good_policy = lambda s: 2 if s[0] < 3 else 1                    # go down, then right
G, steps, end = run_episode(env, good_policy)
print(f"good policy:   return {G:.3f} in {steps} steps, ended at {end}")

random_policy = lambda s: env.rng.integers(4)
results = [run_episode(env, random_policy) for _ in range(1000)]
G = np.array([r[0] for r in results]); ends = [r[2] for r in results]
print(f"random policy over 1000 episodes: average return {G.mean():.3f}")
print(f"  reached treasure {sum(e == (3, 3) for e in ends)}, fell in pit {sum(e == (1, 2) for e in ends)}, ran out of time {sum(e not in [(3, 3), (1, 2)] for e in ends)}")
```

Output:

```text
good policy:   return 0.427 in 6 steps, ended at (3, 3)
random policy over 1000 episodes: average return -0.509
  reached treasure 182, fell in pit 781, ran out of time 37
```

## Quick questions

### Interview questions

**Q1. What is the difference between a reward and a return?**
A reward is the number received after one action. The return is the (discounted) sum of all future rewards, which is what the agent tries to maximise.

**Q2. Why discount future rewards?**
It keeps the sum finite in endless tasks, reflects uncertainty about the future, and makes the agent prefer getting rewards sooner.

**Q3. How is RL different from supervised learning?**
There is no correct action given for each state, only a reward, often delayed; and the agent's actions decide which data it sees next.

### Check yourself

**1.** The policy is...
(a) the reward function (b) the rule that picks an action in each state (c) the environment's physics (d) the discount factor

**2.** With γ = 0, the agent cares about...
(a) only the next reward (b) all future rewards equally (c) only the final reward (d) nothing

**3.** An episode ends when...
(a) the agent receives any reward (b) a terminal state is reached (or a time limit) (c) γ reaches 1 (d) the policy changes

<details>
<summary><b>Answers</b></summary>

1. **(b) the rule that picks an action in each state.** It maps states to actions.
2. **(a) only the next reward.** Everything after the next reward is multiplied by 0.
3. **(b) a terminal state is reached (or a time limit).** Like reaching the treasure or the pit.

</details>

---

Next: [Markov Decision Processes and Value Iteration](../02_Value_Iteration/README.md)
