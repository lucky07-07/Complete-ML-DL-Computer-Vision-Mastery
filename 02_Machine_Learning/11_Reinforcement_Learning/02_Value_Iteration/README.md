# Markov Decision Processes and Value Iteration

> **Time:** about 15 minutes · **Notebook:** [open the notebook](02_value_iteration.ipynb)

## Meaning

A **Markov decision process (MDP)** describes an environment completely: the states, the actions, the **transition probabilities** (where each action can take you, and how likely) and the rewards. *Markov* means the next state depends only on the current state and action, not on the history.

If you know the MDP, you can **plan** without trial and error. The **value** V(s) of a state is the best return you can expect from it. **Value iteration** finds it by repeatedly applying the **Bellman equation**: the value of a state is the best, over actions, of *expected reward plus discounted value of where you land*. Start with all values at 0, sweep over all states, repeat until nothing changes. The best action in each state is the one that achieved the maximum.

## Why we need it

- Gives the exact optimal policy when the model is known and the state space is small.
- The Bellman equation is the foundation of Q-learning, DQN and actor-critic methods.
- Shows clearly how risk (slipping) and costs change the best plan.

## How it works

1. Set V(s) = 0 for every state.
2. For each state and action, compute the expected value: sum over next states of probability × (reward + γ × V(next)).
3. Set V(s) to the best of these; remember the best action.
4. Repeat the sweep until the largest change is tiny.
5. The policy is: in each state, take the action that gave the best value.

## Architecture

<!-- visual: ml-value-iteration -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/11_Reinforcement_Learning/02_Value_Iteration/) to play, pause, step and change the settings.

**Try this:** watch values spread backwards from the goal, one step per sweep. With the defaults (γ 0.95, 20% slip) the start is worth 0.262. Raise the slip to 60%: every plan becomes risky and the start is worth −0.218. Make each step cost 0.5: walking is now expensive and the start value drops to −3.485. Watch how the arrows change in each case.

## Input → output

| Input | Output |
|---|---|
| A complete model of the environment (states, actions, transition probabilities, rewards) and γ | The value of every state and the best action in every state |

## Formula

$$
V_{k+1}(s) = \max_a \sum_{s'} P(s' \mid s, a)\,\big[R(s, a, s') + \gamma V_k(s')\big]
$$

- $V_k(s)$: estimated value of state s after k sweeps
- $P(s' \mid s, a)$: probability of landing in s' after action a in s
- $R$: reward for that move
- $\gamma$: discount factor

## When to use it

- The model of the environment is known and the number of states is small (board games, inventory, small grids).
- As a ground truth to check learning algorithms against.
- Not usable when the model is unknown or the state space is huge; then use Q-learning or deep RL.

## Example

On the 4×4 grid (code below) with no slipping, value iteration converges in 7 sweeps and the start is worth 0.427, exactly the return of the *down, then right* route from the previous lesson. With a 40% chance of slipping sideways, it takes 40 sweeps, the start is worth only 0.109, and the policy changes: next to the pit, the agent moves *up into the wall* (staying put) rather than risk sliding in. With 20% slip, γ = 0.5 gives V(start) = −0.063 (the treasure is too far away to matter), γ = 0.9 gives 0.290 and γ = 0.99 gives 0.659.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Exact optimal policy | Needs the full model |
| Simple to implement | Cost grows with states × actions × next states |
| Handles randomness in transitions | Impossible for continuous or huge state spaces |

## Common mistakes

- Using it when the transition probabilities are only guessed.
- Stopping before convergence and trusting the values.
- Forgetting that terminal states have value 0 after the final reward.

## Python implementation

```python
import numpy as np

N, GOAL, PIT, STEP = 4, (3, 3), (1, 2), -0.04
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]                 # up, right, down, left
ARROWS = "^>v<"

def outcomes(s, a, slip):
    """List of (probability, next_state). With prob. slip the agent slides sideways instead."""
    out = []
    for b, p in [(a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)]:
        r, c = s[0] + MOVES[b][0], s[1] + MOVES[b][1]
        out.append((p, (r, c) if 0 <= r < N and 0 <= c < N else s))
    return out

def reward(s2):
    return 1.0 if s2 == GOAL else -1.0 if s2 == PIT else STEP

def q_values(V, s, gamma, slip):
    return [sum(p * (reward(s2) + gamma * (0 if s2 in (GOAL, PIT) else V[s2])) for p, s2 in outcomes(s, a, slip)) for a in range(4)]

def value_iteration(gamma=0.9, slip=0.0, tol=1e-6):
    V = np.zeros((N, N))
    for sweep in range(1, 1000):
        delta = 0.0
        for r in range(N):
            for c in range(N):
                if (r, c) in (GOAL, PIT): continue
                best = max(q_values(V, (r, c), gamma, slip))     # Bellman update
                delta = max(delta, abs(best - V[r, c])); V[r, c] = best
        if delta < tol: break
    policy = [["G" if (r, c) == GOAL else "X" if (r, c) == PIT else ARROWS[int(np.argmax(q_values(V, (r, c), gamma, slip)))]
               for c in range(N)] for r in range(N)]
    return V, policy, sweep

for slip in [0.0, 0.4]:
    V, pi, sweeps = value_iteration(slip=slip)
    print(f"slip {slip}: converged after {sweeps} sweeps, value of start = {V[0, 0]:.3f}")
    for r in range(N):
        print("   ", " ".join(f"{V[r, c]:6.3f}" for c in range(N)), "    ", " ".join(pi[r]))

for gamma in [0.5, 0.9, 0.99]:
    V, pi, sweeps = value_iteration(gamma=gamma, slip=0.2)
    print(f"gamma {gamma}: {sweeps:3d} sweeps, V(start) = {V[0, 0]:.3f}, first row of the policy: {' '.join(pi[0])}")
```

Output:

```text
slip 0.0: converged after 7 sweeps, value of start = 0.427
     0.427  0.519  0.621  0.734      > > > v
     0.519  0.621  0.000  0.860      > v X v
     0.621  0.734  0.860  1.000      > > > v
     0.734  0.860  1.000  0.000      > > > G
slip 0.4: converged after 40 sweeps, value of start = 0.109
     0.109  0.075  0.003  0.156      v v ^ v
     0.215  0.175  0.000  0.310      v < X >
     0.342  0.476  0.663  0.858      v v v v
     0.435  0.621  0.858  0.000      > > > G
gamma 0.5:  14 sweeps, V(start) = -0.063, first row of the policy: v v ^ v
gamma 0.9:  18 sweeps, V(start) = 0.290, first row of the policy: v v > v
gamma 0.99:  21 sweeps, V(start) = 0.659, first row of the policy: v < > v
```

## Quick questions

### Interview questions

**Q1. What does the Bellman equation say?**
The value of a state equals the best expected immediate reward plus the discounted value of the next state. It turns a long-term problem into a one-step look-ahead.

**Q2. Why does value iteration converge?**
Each sweep is a contraction when γ < 1: the gap to the true values shrinks by at least a factor γ, so the values settle.

**Q3. What is the difference between value iteration and policy iteration?**
Policy iteration alternates between fully evaluating a fixed policy and improving it; value iteration folds both into one max-update per sweep.

### Check yourself

**1.** Value iteration needs...
(a) only sample episodes (b) the transition probabilities and rewards (c) a neural network (d) labelled actions

**2.** Markov means the next state depends on...
(a) the whole history (b) only the current state and action (c) only the reward (d) nothing

**3.** A higher slip probability usually makes the start state's value...
(a) higher (b) lower (c) unchanged (d) infinite

<details>
<summary><b>Answers</b></summary>

1. **(b) the transition probabilities and rewards.** It is planning with a known model.
2. **(b) only the current state and action.** The present summarises the past.
3. **(b) lower.** Plans become riskier and longer.

</details>

---

Previous: [The Agent-Environment Loop](../01_Agent_Environment_Loop/README.md) · Next: [Q-Learning and SARSA](../03_Q_Learning/README.md)
