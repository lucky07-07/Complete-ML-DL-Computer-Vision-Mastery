"""Chapter 11: Reinforcement learning."""

CHAPTER = {
    "folder": "11_Reinforcement_Learning",
    "title": "11 - Reinforcement Learning",
    "intro": "Learning by trial and error. An agent acts in an environment, receives rewards and learns which actions lead to the most reward over time: planning with a known model (value iteration), learning action values from experience (Q-learning, SARSA, deep Q-networks) and learning the policy directly (policy gradients, actor-critic, PPO).",
    "background": "Probability and expected value (Phase 0 maths); neural networks for the DQN lesson. All environments here are small and written from scratch in NumPy, so no extra library is needed.",
    "lessons": [
        {
            "slug": "01_Agent_Environment_Loop",
            "title": "The Agent-Environment Loop",
            "line": "state, action, reward, next state: repeat",
            "time": 13,
            "meaning": "**Reinforcement learning (RL)** is learning what to do from rewards, without being told the right answer. An **agent** looks at the **state** of its **environment**, picks an **action**, and the environment answers with a **reward** (a number, good or bad) and a new state. The rule the agent uses to pick actions is its **policy**. The goal is to collect as much reward as possible over time, measured by the **return**: the sum of rewards, with later rewards counted a little less (multiplied by a **discount** γ per step).\n\n*Analogy:* training a dog. Nobody shows it the exact movements; it tries things and learns from the treats (rewards) which behaviour pays off, including behaviour that pays off only a few steps later.",
            "why": [
                "Many problems are sequences of decisions where the right answer is not known, only how good the outcome was: games, robots, recommendations, traffic lights.",
                "Actions change what the agent sees next, which ordinary supervised learning does not handle.",
                "It is the framework behind game-playing agents and the fine-tuning of language models with human feedback (RLHF).",
            ],
            "how": [
                "The environment gives the starting state.",
                "The agent's policy picks an action.",
                "The environment returns a reward and the next state, and says if the episode is over.",
                "Add the reward to the return (discounted by γ per step) and repeat until the episode ends.",
                "Learning algorithms (next lessons) change the policy to get a higher return on average.",
            ],
            "visual": "ml-rl-loop",
            "notice": "**Try this:** with the good (planned) policy the agent reaches the +1 treasure at step 11; each step costs a little, and with γ = 0.9 the return is 0.088. Switch to the random policy: after 59 steps it is still wandering, with a return of −0.399. Lower γ and see how much less the distant treasure is worth.",
            "io": ("A state from the environment", "An action; then the environment returns a reward and the next state"),
            "formula": "G_t = r_{t+1} + \\gamma\\, r_{t+2} + \\gamma^2 r_{t+3} + \\dots = \\sum_{k=0}^{\\infty} \\gamma^k r_{t+k+1}",
            "symbols": [("G_t", "the return from time t"), ("r", "a reward"), ("\\gamma", "discount factor between 0 and 1: how much the future counts")],
            "when": [
                "Decisions in sequence, where actions affect future situations.",
                "Feedback is a reward, not a correct label.",
                "You can simulate the environment or safely collect lots of experience; if a fixed dataset of correct answers exists, supervised learning is simpler.",
            ],
            "example": "In a 4×4 grid (code below), the agent starts top-left, the treasure (+1) is bottom-right, a pit (−1) is in the second row, and each move costs 0.04. The policy *go down, then right* reaches the treasure in 6 steps with a return of 0.427 (γ = 0.9). A random policy, over 1,000 episodes, averages −0.509: it falls into the pit 781 times, finds the treasure 182 times and runs out of time 37 times.",
            "pros": ["Learns from rewards alone", "Handles delayed consequences", "Very general framework"],
            "cons": ["Needs a lot of experience", "Designing the reward is hard", "Learning can be unstable"],
            "mistakes": [
                "Rewards that can be gamed (the agent finds a loophole instead of solving the task).",
                "Forgetting the discount: a γ close to 1 values the far future, a small γ makes the agent short-sighted.",
                "Judging a policy from one episode; returns are random, so average many.",
            ],
            "code": '''import numpy as np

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

# %%
random_policy = lambda s: env.rng.integers(4)
results = [run_episode(env, random_policy) for _ in range(1000)]
G = np.array([r[0] for r in results]); ends = [r[2] for r in results]
print(f"random policy over 1000 episodes: average return {G.mean():.3f}")
print(f"  reached treasure {sum(e == (3, 3) for e in ends)}, fell in pit {sum(e == (1, 2) for e in ends)}, ran out of time {sum(e not in [(3, 3), (1, 2)] for e in ends)}")''',
            "questions": [
                ("What is the difference between a reward and a return?", "A reward is the number received after one action. The return is the (discounted) sum of all future rewards, which is what the agent tries to maximise."),
                ("Why discount future rewards?", "It keeps the sum finite in endless tasks, reflects uncertainty about the future, and makes the agent prefer getting rewards sooner."),
                ("How is RL different from supervised learning?", "There is no correct action given for each state, only a reward, often delayed; and the agent's actions decide which data it sees next."),
            ],
            "mcq": [
                ("The policy is...", ["the reward function", "the rule that picks an action in each state", "the environment's physics", "the discount factor"], 1, "It maps states to actions."),
                ("With γ = 0, the agent cares about...", ["only the next reward", "all future rewards equally", "only the final reward", "nothing"], 0, "Everything after the next reward is multiplied by 0."),
                ("An episode ends when...", ["the agent receives any reward", "a terminal state is reached (or a time limit)", "γ reaches 1", "the policy changes"], 1, "Like reaching the treasure or the pit."),
            ],
        },
        {
            "slug": "02_Value_Iteration",
            "title": "Markov Decision Processes and Value Iteration",
            "line": "plan by repeatedly looking one step ahead",
            "time": 15,
            "meaning": "A **Markov decision process (MDP)** describes an environment completely: the states, the actions, the **transition probabilities** (where each action can take you, and how likely) and the rewards. *Markov* means the next state depends only on the current state and action, not on the history.\n\nIf you know the MDP, you can **plan** without trial and error. The **value** V(s) of a state is the best return you can expect from it. **Value iteration** finds it by repeatedly applying the **Bellman equation**: the value of a state is the best, over actions, of *expected reward plus discounted value of where you land*. Start with all values at 0, sweep over all states, repeat until nothing changes. The best action in each state is the one that achieved the maximum.",
            "why": [
                "Gives the exact optimal policy when the model is known and the state space is small.",
                "The Bellman equation is the foundation of Q-learning, DQN and actor-critic methods.",
                "Shows clearly how risk (slipping) and costs change the best plan.",
            ],
            "how": [
                "Set V(s) = 0 for every state.",
                "For each state and action, compute the expected value: sum over next states of probability × (reward + γ × V(next)).",
                "Set V(s) to the best of these; remember the best action.",
                "Repeat the sweep until the largest change is tiny.",
                "The policy is: in each state, take the action that gave the best value.",
            ],
            "visual": "ml-value-iteration",
            "notice": "**Try this:** watch values spread backwards from the goal, one step per sweep. With the defaults (γ 0.95, 20% slip) the start is worth 0.262. Raise the slip to 60%: every plan becomes risky and the start is worth −0.218. Make each step cost 0.5: walking is now expensive and the start value drops to −3.485. Watch how the arrows change in each case.",
            "io": ("A complete model of the environment (states, actions, transition probabilities, rewards) and γ", "The value of every state and the best action in every state"),
            "formula": "V_{k+1}(s) = \\max_a \\sum_{s'} P(s' \\mid s, a)\\,\\big[R(s, a, s') + \\gamma V_k(s')\\big]",
            "symbols": [("V_k(s)", "estimated value of state s after k sweeps"), ("P(s' \\mid s, a)", "probability of landing in s' after action a in s"), ("R", "reward for that move"), ("\\gamma", "discount factor")],
            "when": [
                "The model of the environment is known and the number of states is small (board games, inventory, small grids).",
                "As a ground truth to check learning algorithms against.",
                "Not usable when the model is unknown or the state space is huge; then use Q-learning or deep RL.",
            ],
            "example": "On the 4×4 grid (code below) with no slipping, value iteration converges in 7 sweeps and the start is worth 0.427, exactly the return of the *down, then right* route from the previous lesson. With a 40% chance of slipping sideways, it takes 40 sweeps, the start is worth only 0.109, and the policy changes: next to the pit, the agent moves *up into the wall* (staying put) rather than risk sliding in. With 20% slip, γ = 0.5 gives V(start) = −0.063 (the treasure is too far away to matter), γ = 0.9 gives 0.290 and γ = 0.99 gives 0.659.",
            "pros": ["Exact optimal policy", "Simple to implement", "Handles randomness in transitions"],
            "cons": ["Needs the full model", "Cost grows with states × actions × next states", "Impossible for continuous or huge state spaces"],
            "mistakes": [
                "Using it when the transition probabilities are only guessed.",
                "Stopping before convergence and trusting the values.",
                "Forgetting that terminal states have value 0 after the final reward.",
            ],
            "code": '''import numpy as np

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

# %%
for gamma in [0.5, 0.9, 0.99]:
    V, pi, sweeps = value_iteration(gamma=gamma, slip=0.2)
    print(f"gamma {gamma}: {sweeps:3d} sweeps, V(start) = {V[0, 0]:.3f}, first row of the policy: {' '.join(pi[0])}")''',
            "questions": [
                ("What does the Bellman equation say?", "The value of a state equals the best expected immediate reward plus the discounted value of the next state. It turns a long-term problem into a one-step look-ahead."),
                ("Why does value iteration converge?", "Each sweep is a contraction when γ < 1: the gap to the true values shrinks by at least a factor γ, so the values settle."),
                ("What is the difference between value iteration and policy iteration?", "Policy iteration alternates between fully evaluating a fixed policy and improving it; value iteration folds both into one max-update per sweep."),
            ],
            "mcq": [
                ("Value iteration needs...", ["only sample episodes", "the transition probabilities and rewards", "a neural network", "labelled actions"], 1, "It is planning with a known model."),
                ("Markov means the next state depends on...", ["the whole history", "only the current state and action", "only the reward", "nothing"], 1, "The present summarises the past."),
                ("A higher slip probability usually makes the start state's value...", ["higher", "lower", "unchanged", "infinite"], 1, "Plans become riskier and longer."),
            ],
        },
        {
            "slug": "03_Q_Learning",
            "title": "Q-Learning and SARSA",
            "line": "learn action values by trial and error, without a model",
            "time": 16,
            "meaning": "Usually we do **not** know the transition probabilities. **Q-learning** learns from experience instead. It keeps a table Q(s, a): the expected return of taking action a in state s and acting well afterwards. After every step it nudges Q(s, a) towards a **target**: the reward received plus γ times the best Q-value of the next state (**temporal-difference learning**).\n\nTo learn, the agent must sometimes try actions that look worse: with an **ε-greedy** policy it acts randomly with probability ε and greedily otherwise (**exploration vs exploitation**).\n\n**SARSA** is the same, except the target uses the action the agent will **actually take** next (which may be random), not the best one. Q-learning learns the best policy as if it never explored (**off-policy**); SARSA learns the value of the policy it is actually following, exploration included (**on-policy**), so it learns to stay away from danger.",
            "why": [
                "Needs no model of the environment, only experience.",
                "Provably finds the optimal action values in small problems (with enough exploration).",
                "The idea behind DQN and much of modern RL.",
            ],
            "how": [
                "Start with Q(s, a) = 0 everywhere.",
                "In state s, pick action a ε-greedily; observe reward r and next state s'.",
                "Q-learning target: r + γ max over a' of Q(s', a'). SARSA target: r + γ Q(s', a'), with a' the action actually chosen next.",
                "Update Q(s, a) ← Q(s, a) + α (target − Q(s, a)).",
                "Repeat for many episodes; the greedy policy takes the best Q in each state.",
            ],
            "visual": "ml-q-learning",
            "notice": "**Try this:** the cliff-walking task. Q-learning's greedy route hugs the cliff edge (11 steps); SARSA takes a longer, safer route (15 steps). But while learning with ε = 0.1, Q-learning keeps falling off when it explores, averaging −49.4 per episode over the last 20, versus −27.1 for SARSA. Set ε to 0: both stop exploring, take the same path and score −11.",
            "io": ("Experience: (state, action, reward, next state) one step at a time", "A table of action values Q(s, a) and the greedy policy from it"),
            "formula": "Q(s,a) \\leftarrow Q(s,a) + \\alpha\\,\\big[r + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\big]",
            "symbols": [("Q(s,a)", "estimated return of action a in state s"), ("\\alpha", "learning rate"), ("r + \\gamma \\max_{a'} Q(s',a')", "the TD target (SARSA uses Q(s', a') of the action actually taken)"), ("\\varepsilon", "probability of a random action while learning")],
            "when": [
                "The model is unknown but you can interact with the environment many times.",
                "States and actions are few enough for a table (otherwise use DQN).",
                "SARSA when mistakes during learning are costly; Q-learning when only the final policy matters.",
            ],
            "example": "On the classic 4×12 cliff walk (code below; falling off costs −100 and sends you back to the start), after 1,000 episodes with ε = 0.1, Q-learning's greedy route is the 13-step path right along the cliff edge, and SARSA's is a 17-step path along the top row. While learning, SARSA averages −21.8 per episode over the last 100, Q-learning −48.5, because Q-learning's exploratory moves near the edge often fall off.",
            "pros": ["No model needed", "Simple update rule", "Q-learning converges to the optimal values in small problems"],
            "cons": ["A table cannot handle large or continuous state spaces", "Needs many episodes", "Sensitive to α and ε"],
            "mistakes": [
                "Never exploring (ε = 0 from the start): the agent can get stuck on its first idea.",
                "Judging Q-learning by its returns during training, which include exploration.",
                "Updating terminal states with a bootstrap term (the target is just r).",
            ],
            "code": '''import numpy as np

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
    return "\\n".join(" ".join(row) for row in grid)

for method in ["Q-learning", "SARSA"]:
    Q, totals = train(method)
    path = greedy_path(Q)
    print(f"{method}: greedy route {len(path) - 1} steps, average reward per episode while learning (last 100): {totals[-100:].mean():.1f}")
    print(draw(path))''',
            "questions": [
                ("Why is Q-learning called off-policy?", "Its target uses the best next action, so it learns the value of the greedy policy even though it behaves ε-greedily. SARSA's target uses the action actually taken, so it learns the value of the behaviour policy (on-policy)."),
                ("Why does SARSA choose the safer path on the cliff?", "Its values include the chance of a random exploratory step; next to the cliff, that chance means a −100, so cells along the edge get low values."),
                ("What is the exploration–exploitation trade-off?", "Exploiting uses current knowledge to get reward now; exploring tries other actions to find better ones. Too little exploration can miss the best policy; too much wastes reward."),
            ],
            "mcq": [
                ("The Q-learning target is...", ["r only", "r + γ · max Q(s', a')", "r + γ · Q(s', a') of a random a'", "the final return of the episode"], 1, "It bootstraps from the best next action."),
                ("ε-greedy means...", ["always take the best action", "take a random action with probability ε, otherwise the best", "take the worst action", "never repeat an action"], 1, "That is how it explores."),
                ("On the cliff walk, SARSA's route is...", ["shorter and riskier", "longer and safer", "identical to Q-learning's", "random"], 1, "It accounts for its own exploration."),
            ],
        },
        {
            "slug": "04_Deep_Q_Networks",
            "title": "Deep Q-Networks (DQN)",
            "line": "Q-learning with a neural network, a replay buffer and a target network",
            "time": 17,
            "meaning": "A Q-table needs one row per state, which is impossible when the state is a position on a continuous line, a set of sensor readings or a screen of pixels. A **deep Q-network (DQN)** replaces the table with a **neural network** that takes the state and outputs one Q-value per action. It is trained to match the same target as Q-learning.\n\nTraining a network on its own moving targets is unstable, so DQN adds two tricks:\n\n- **Experience replay:** store every transition in a **buffer** and train on random mini-batches from it. This breaks the correlation between consecutive steps and reuses old experience.\n- **Target network:** compute targets with a frozen copy of the network that is updated only every few hundred steps, so the target does not move with every update.",
            "why": [
                "Handles large or continuous state spaces where a table is impossible.",
                "Generalises: similar states get similar values without visiting each one.",
                "DQN was the first method to learn many Atari games from pixels.",
            ],
            "how": [
                "Act ε-greedily using the network's Q-values; store (s, a, r, s', done) in the replay buffer.",
                "Sample a random mini-batch from the buffer.",
                "Targets: y = r + γ · max Q_target(s', a') (just r if done).",
                "Train the network to reduce (Q(s, a) − y)² on the batch.",
                "Every C steps, copy the network's weights into the target network.",
            ],
            "visual": "ml-dqn",
            "notice": "**Try this:** a continuous corridor with +0.3 at the left end and +1 at the right. With replay and a target network, the learned Q-curves make the agent go right from 90.2% of positions and the average return over the last 20 episodes is 0.430. Turn the target network off: 0.411. Turn replay off (learn only from the latest step): only 43.9% of positions go right and the return drops to 0.216.",
            "io": ("A state vector (numbers, or pixels)", "One Q-value per action; the agent takes the largest"),
            "formula": "\\mathcal{L}(\\theta) = \\mathbb{E}_{(s,a,r,s') \\sim \\text{buffer}}\\Big[\\big(r + \\gamma \\max_{a'} Q_{\\theta^-}(s', a') - Q_\\theta(s, a)\\big)^2\\Big]",
            "symbols": [("\\theta", "the network's weights"), ("\\theta^-", "the target network's (frozen) weights"), ("\\text{buffer}", "the replay memory of past transitions")],
            "when": [
                "Discrete actions with a large or continuous state (sensors, images).",
                "Enough interaction to fill a replay buffer.",
                "For continuous actions (steering angles, torques) use policy-gradient or actor-critic methods instead.",
            ],
            "example": "On a continuous corridor (code below): the +1 exit is on the right and the +0.3 exit on the left, with γ = 0.8. For steps of exactly 0.1, the best policy is to go left only when x is below about 0.23. Averaged over 3 seeds, a DQN with replay and a target network agrees with that policy at 92% of positions; with replay but no target network, 91%; without replay, 82% (with a target network) and 77% (with neither). The returns while learning are all similar (0.42 to 0.44), because the right exit is the best choice in most places, so the difference shows in the policy, not the score.",
            "pros": ["Scales Q-learning to big state spaces", "Replay reuses experience efficiently", "Well understood, many improvements (Double, Dueling, Prioritised)"],
            "cons": ["Only discrete actions", "Many hyperparameters; training can be unstable", "Overestimates Q-values (fixed by Double DQN)"],
            "mistakes": [
                "Training only on the latest transition (correlated data, forgetting).",
                "Computing the target with the same network being updated.",
                "Judging only by the return, which can hide a poor policy in rarely visited states.",
            ],
            "code": '''import numpy as np, torch, torch.nn as nn, random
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
          f"agrees with the optimal policy {np.mean([r[1] for r in res]):.0%}")''',
            "questions": [
                ("Why does DQN need experience replay?", "Consecutive steps are highly correlated, and training on them in order makes the network chase the latest situation and forget others. Random mini-batches from a buffer look more like independent data and reuse each experience many times."),
                ("What problem does the target network solve?", "With one network, every update also moves the target, so the network chases a moving goal and can diverge. A frozen copy keeps targets still for a while."),
                ("What is Double DQN?", "It chooses the best next action with the online network but evaluates it with the target network, reducing the overestimation caused by taking a max over noisy estimates."),
            ],
            "mcq": [
                ("A DQN outputs...", ["one probability per action", "one Q-value per action", "the next state", "the reward"], 1, "It replaces the Q-table."),
                ("Experience replay trains on...", ["only the last transition", "random mini-batches of stored transitions", "expert demonstrations only", "the test set"], 1, "That breaks correlations."),
                ("The target network is updated...", ["every step by gradient descent", "by copying the main network every C steps", "never", "by a human"], 1, "It stays frozen between copies."),
            ],
        },
        {
            "slug": "05_Policy_Gradients",
            "title": "Policy Gradients (REINFORCE)",
            "line": "make actions that paid off more likely",
            "time": 15,
            "meaning": "Instead of learning values and acting greedily, **policy-gradient** methods learn the **policy itself**: a function (often a network ending in a softmax) that gives the probability of each action. After acting, they increase the probability of actions that led to high returns and decrease it for low returns, by gradient ascent on the expected return.\n\n**REINFORCE** is the simplest: for each action taken, step in the direction of ∇ log π(a | s), scaled by the return that followed. Because returns are noisy, a **baseline** (for example the average return) is subtracted: actions better than usual are pushed up, worse than usual pushed down. The baseline does not change the average direction, but it greatly reduces the noise.",
            "why": [
                "Works with continuous actions (a probability distribution over steering angles, for example).",
                "Can learn random (stochastic) policies, which are sometimes optimal.",
                "The basis of actor-critic, PPO and RLHF for language models.",
            ],
            "how": [
                "Run the current policy and record actions and rewards.",
                "For each action, compute the return G that followed (or the reward, in a one-step task).",
                "Compute the advantage: G minus a baseline b.",
                "Update θ ← θ + α · (G − b) · ∇ log π(a | s).",
                "Repeat with fresh experience from the updated policy.",
            ],
            "visual": "ml-policy-gradient",
            "notice": "**Try this:** three slot machines paying 5.0, 5.5 and 6.0 on average, with lots of noise. With a baseline, 20 runs end with π(best arm) at 68.7% on average and a spread of only 4.6% between runs. Turn the baseline off: the average is similar (70.6%) but the spread triples to 14.9%, so individual runs are far less predictable. Raise the learning rate to see both speed up and get noisier.",
            "io": ("Experience: states, actions taken and the returns that followed", "Updated policy parameters: higher probabilities for actions that did better than the baseline"),
            "formula": "\\nabla_\\theta J(\\theta) = \\mathbb{E}\\big[(G_t - b)\\,\\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)\\big]",
            "symbols": [("J(\\theta)", "expected return of the policy"), ("\\pi_\\theta(a \\mid s)", "probability of action a in state s"), ("G_t", "return after time t"), ("b", "baseline, for example the average return")],
            "when": [
                "Continuous or very many actions, or when a random policy is useful.",
                "As the base for actor-critic and PPO (next lesson), which are more efficient.",
                "Plain REINFORCE is rarely used alone on hard tasks: it is very noisy and needs many samples.",
            ],
            "example": "On the three-armed bandit (code below), REINFORCE with a learning rate of 0.05, 8 pulls per update and 120 updates ends, over 20 runs, with π(best arm) at 60.4% on average without a baseline (spread 18.7%, worst run 14.3%, so one run favoured a worse arm) and 67.2% with a baseline (spread 5.8%, worst run 50.1%). Measured directly at the start, the single-sample gradient for the best arm averages about 0.2 either way (0.202 without, 0.176 with a baseline, the same within noise), but its standard deviation falls from 2.902 to 0.952.",
            "pros": ["Learns the policy directly", "Works with continuous actions", "Simple, unbiased gradient estimate"],
            "cons": ["Very high variance (noisy)", "Needs many samples", "Each batch is used once (on-policy)"],
            "mistakes": [
                "Leaving out the baseline when rewards are all positive.",
                "Re-using old data as if it came from the current policy.",
                "A learning rate so large that the policy jumps to one action too early and stops exploring.",
            ],
            "code": '''import numpy as np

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

# %%
rng = np.random.default_rng(0); pi = softmax(np.zeros(3)); g = {False: [], True: []}
for _ in range(5000):
    a = rng.choice(3, p=pi); r = MEANS[a] + rng.normal(0, 2)
    for b in [False, True]:
        g[b].append(((r - (MEANS @ pi if b else 0)) * (np.eye(3)[a] - pi))[2])
print(f"one-sample gradient for arm C at the start: mean {np.mean(g[False]):.3f} (no baseline) vs {np.mean(g[True]):.3f} (baseline)")
print(f"                                             std  {np.std(g[False]):.3f} (no baseline) vs {np.std(g[True]):.3f} (baseline)")''',
            "questions": [
                ("Why does subtracting a baseline not bias the gradient?", "The expected value of b · ∇ log π(a) is b times the gradient of the sum of probabilities, which is the gradient of 1, i.e. zero. So the average direction is unchanged; only the noise changes."),
                ("What does ∇ log π(a | s) point towards?", "The direction in parameter space that makes action a more likely in state s."),
                ("Why are policy gradients on-policy?", "The gradient formula assumes the actions were drawn from the current policy. Data from an older policy needs a correction (importance ratio), which PPO handles carefully."),
            ],
            "mcq": [
                ("REINFORCE increases the probability of actions...", ["that were taken most often", "in proportion to (return − baseline)", "at random", "that had the lowest return"], 1, "Better-than-usual actions go up."),
                ("The baseline mainly reduces...", ["the bias", "the variance (noise) of the gradient", "the number of actions", "the discount"], 1, "The average direction stays the same."),
                ("Policy gradients are especially useful for...", ["continuous actions", "only tables", "sorting data", "supervised regression"], 0, "The policy can output a continuous distribution."),
            ],
        },
        {
            "slug": "06_Actor_Critic_and_PPO",
            "title": "Actor-Critic and PPO",
            "line": "a critic judges each action; PPO clips updates so they stay safe",
            "time": 17,
            "meaning": "An **actor-critic** method has two parts:\n\n- The **actor** is the policy, which chooses actions.\n- The **critic** learns a value function and judges each action by its **advantage**: how much better it turned out than the critic expected.\n\nUsing the advantage instead of the raw return gives a much less noisy gradient.\n\n**PPO (proximal policy optimisation)** makes actor-critic more sample-efficient and stable. It reuses each batch of experience for several gradient steps. To stop the policy from changing too much, it looks at the **ratio** r = (new probability of action a) ÷ (old probability of a) and **clips** it to the range [1 − ε, 1 + ε]. Once an action's probability has moved more than ε in the helpful direction, that sample stops pushing. PPO is the default algorithm in many RL libraries and was used to fine-tune ChatGPT-style models with human feedback.",
            "why": [
                "The critic lowers the variance of policy gradients.",
                "Several epochs per batch use experience more efficiently than REINFORCE.",
                "Clipping prevents destructive, oversized updates, with a very simple rule.",
            ],
            "how": [
                "Collect a batch of experience with the current policy (store each action's probability at that moment).",
                "The critic estimates values; compute advantages (often normalised to mean 0, std 1).",
                "For several epochs: compute the ratio r = (new probability of a) ÷ (old probability of a) and the objective min(r·A, clip(r, 1−ε, 1+ε)·A); take gradient steps.",
                "Update the critic towards the observed returns.",
                "Repeat with a new batch.",
            ],
            "visual": "ml-ppo",
            "notice": "**Try this:** the left panels show the clipped objective. For a good action (A > 0) it stops rewarding the ratio beyond 1 + ε; for a bad action (A < 0) it stops below 1 − ε. On the right, each policy update's size (KL divergence) is plotted on a log scale. Without clipping, the very first update has KL 1.999 and the largest 6.312: the policy lurches. With PPO (ε 0.2) they are 0.041 and 0.145. Both end at nearly the same policy (99.9% vs 99.4% on the best arm).",
            "io": ("A batch of experience: states, actions, old probabilities, rewards", "An updated policy (actor) and value function (critic), with each policy update kept small"),
            "formula": "L^{\\text{CLIP}}(\\theta) = \\mathbb{E}\\Big[\\min\\big(r_t(\\theta) A_t,\\ \\text{clip}(r_t(\\theta), 1-\\varepsilon, 1+\\varepsilon)\\,A_t\\big)\\Big], \\quad r_t = \\frac{\\pi_\\theta(a_t \\mid s_t)}{\\pi_{\\text{old}}(a_t \\mid s_t)}",
            "symbols": [("A_t", "advantage: how much better than the critic expected"), ("r_t(\\theta)", "probability ratio between the new and the old policy"), ("\\varepsilon", "clip range, typically 0.1 to 0.3")],
            "when": [
                "A strong default for most RL problems, with discrete or continuous actions.",
                "When stability matters more than squeezing out sample efficiency.",
                "Fine-tuning language models from human or AI feedback (RLHF).",
            ],
            "example": "On the three-armed bandit (code below), each update uses a batch of 16 pulls for 10 epochs with a large learning rate, and the critic is a running estimate of the expected reward. Over 20 runs without clipping, the first update has an average KL of 0.214 and the largest update 0.741; with PPO's clip (ε = 0.2) they are 0.020 and 0.039. Both end with the best arm at about 96% on average (96.4% vs 96.5%), but the worst run without clipping ends at 64.5%, against 87.7% with PPO.",
            "pros": ["Stable and robust to hyperparameters", "Reuses each batch for several epochs", "Simple to implement; works for discrete and continuous actions"],
            "cons": ["Still on-policy: needs fresh data regularly", "Less sample-efficient than off-policy methods like SAC", "Many implementation details matter (advantage normalisation, clipping, entropy bonus)"],
            "mistakes": [
                "Forgetting to store the old action probabilities at collection time.",
                "Too many epochs or too large a learning rate, so the ratio leaves the clip range for most samples.",
                "Not normalising advantages, which makes the step size depend on the reward scale.",
            ],
            "code": '''import numpy as np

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
          f"final pi(best) mean {final.mean():.1%}, worst run {final.min():.1%}")''',
            "questions": [
                ("What does the critic add to policy gradients?", "A learned estimate of the expected return, so each action is judged by its advantage (better or worse than expected), which lowers the variance."),
                ("Why does PPO clip the probability ratio?", "Reusing a batch for many steps can move the policy far from the one that collected the data, where the gradient estimate is no longer reliable. Clipping removes the incentive to move further than ε per batch."),
                ("How does PPO relate to TRPO?", "TRPO enforces a hard KL-divergence limit on each update with a complex second-order method; PPO gets a similar effect with the simple clipped objective and ordinary gradient steps."),
            ],
            "mcq": [
                ("In actor-critic, the critic...", ["chooses the actions", "estimates values to judge actions", "generates the environment", "clips gradients"], 1, "The actor acts; the critic evaluates."),
                ("PPO's ratio r is...", ["new probability / old probability of the action", "reward / return", "critic / actor", "ε / γ"], 0, "It measures how much the policy changed for that action."),
                ("For a good action, PPO stops increasing the objective when the ratio exceeds...", ["1 − ε", "1 + ε", "0", "γ"], 1, "Beyond 1 + ε the sample gives no more push."),
            ],
        },
    ],
}
