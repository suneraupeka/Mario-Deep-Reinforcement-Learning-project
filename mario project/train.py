from en_setup import make_env
from agent import DQNAgent
import numpy as np

env = make_env()
num_actions = env.action_space.n
agent = DQNAgent(input_channels=4, num_actions=num_actions)

NUM_EPISODES = 1000

for episode in range(NUM_EPISODES):
    state = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = agent.select_action(state)
        next_state, reward, done, info = env.step(action)

        agent.memory.push(state, action, reward, next_state, done)
        agent.learn()

        state = next_state
        total_reward += reward

    print(f"Episode {episode+1} | Reward: {total_reward:.1f} | Epsilon: {agent.epsilon:.3f}")

env.close()