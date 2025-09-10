import gym

env = gym.make('CartPole-v1')
print("Max steps:", env.spec.max_episode_steps)  # 应输出 500