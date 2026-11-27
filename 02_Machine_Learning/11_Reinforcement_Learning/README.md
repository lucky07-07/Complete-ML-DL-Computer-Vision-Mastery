# 11 - Reinforcement Learning

Learning by trial and error. An agent acts in an environment, receives rewards and learns which actions lead to the most reward over time: planning with a known model (value iteration), learning action values from experience (Q-learning, SARSA, deep Q-networks) and learning the policy directly (policy gradients, actor-critic, PPO).

## Lessons

Start anywhere. Every lesson is open, and the order below is only a suggestion.

1. [The Agent-Environment Loop](01_Agent_Environment_Loop/README.md): state, action, reward, next state: repeat
2. [Markov Decision Processes and Value Iteration](02_Value_Iteration/README.md): plan by repeatedly looking one step ahead
3. [Q-Learning and SARSA](03_Q_Learning/README.md): learn action values by trial and error, without a model
4. [Deep Q-Networks (DQN)](04_Deep_Q_Networks/README.md): Q-learning with a neural network, a replay buffer and a target network
5. [Policy Gradients (REINFORCE)](05_Policy_Gradients/README.md): make actions that paid off more likely
6. [Actor-Critic and PPO](06_Actor_Critic_and_PPO/README.md): a critic judges each action; PPO clips updates so they stay safe

## Helpful background (optional)

Probability and expected value (Phase 0 maths); neural networks for the DQN lesson. All environments here are small and written from scratch in NumPy, so no extra library is needed.

## Your progress

Tick what you finish on the [Progress](../../PROGRESS.md) page, in any order you like.

[All Machine Learning chapters](../README.md)
