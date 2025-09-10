import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import torch.multiprocessing as mp
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Hyperparameters
n_train_processes = 2
learning_rate = 0.0002
update_interval = 100  # 多少步更新全局模型
gamma = 0.999
max_train_ep = 30000
max_test_ep = 4000

class ActorCritic(nn.Module):
    def __init__(self):
        super(ActorCritic, self).__init__()
        self.fc1 = nn.Linear(4, 256)
        self.fc_pi = nn.Linear(256, 2)
        self.fc_v = nn.Linear(256, 1)

    def pi(self, x, softmax_dim=0):
        x = F.relu(self.fc1(x))
        x = self.fc_pi(x)
        prob = F.softmax(x, dim=softmax_dim)
        return prob

    def v(self, x):
        x = F.relu(self.fc1(x))
        v = self.fc_v(x)
        return v

def train(global_model, rank):
    local_model = ActorCritic()
    local_model.load_state_dict(global_model.state_dict())

    optimizer = optim.Adam(global_model.parameters(), lr=learning_rate)

    env = gym.make('CartPole-v1')

    for n_epi in range(max_train_ep):
        done = False
        s, _ = env.reset()
        while not done:
            s_lst, a_lst, r_lst = [], [], []
            for t in range(update_interval):
                prob = local_model.pi(torch.from_numpy(s).float())
                m = Categorical(prob)
                a = m.sample().item()
                s_prime, r, done, _, _ = env.step(a)

                s_lst.append(s)
                a_lst.append([a])
                r_lst.append(r)

                s = s_prime
                if done:
                    break

            s_final = torch.tensor(s_prime, dtype=torch.float)
            R = 0.0 if done else local_model.v(s_final).item()
            td_target_lst = []
            for reward in r_lst[::-1]:
                R = gamma * R + reward
                td_target_lst.append([R])
            td_target_lst.reverse()

            s_batch = torch.tensor(np.array(s_lst), dtype=torch.float)
            a_batch = torch.tensor(np.array(a_lst))
            td_target = torch.tensor(np.array(td_target_lst))

            advantage = td_target - local_model.v(s_batch)

            pi = local_model.pi(s_batch, softmax_dim=1)
            pi_a = pi.gather(1, a_batch)
            loss = -torch.log(pi_a) * advantage.detach() + \
                F.smooth_l1_loss(local_model.v(s_batch), td_target.detach())

            optimizer.zero_grad()
            loss.mean().backward()
            for global_param, local_param in zip(global_model.parameters(), local_model.parameters()):
                global_param._grad = local_param.grad
            optimizer.step()
            local_model.load_state_dict(global_model.state_dict())  # 直接更新全局模型

    env.close()
    print("Training process {} reached maximum episode.".format(rank))

def test(global_model):
    env = gym.make('CartPole-v1')
    score = 0.0
    print_interval = 20

    # 用于存储得分数据
    scores = []
    smoothed_scores = []

    # 创建动态图表
    fig, ax = plt.subplots()
    line, = ax.plot([], [], label='Score')
    smoothed_line, = ax.plot([], [], label='Smoothed Score')
    ax.legend()
    ax.set_xlim(0, max_test_ep)
    ax.set_ylim(0, 500)  # 修改y轴范围为0到500
    ax.set_xlabel('Episode')
    ax.set_ylabel('Score')

    def update(frame):
        nonlocal score
        done = False
        s, _ = env.reset()
        while not done:
            prob = global_model.pi(torch.from_numpy(s).float())
            a = Categorical(prob).sample().item()
            s_prime, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            s = s_prime
            score += r

        scores.append(score)
        score = 0.0

        # 计算平滑后的得分
        if len(scores) > 100:
            smoothed_scores.append(np.mean(scores[-100:]))
        else:
            smoothed_scores.append(np.mean(scores))

        # 更新图表数据
        line.set_data(range(len(scores)), scores)
        smoothed_line.set_data(range(len(smoothed_scores)), smoothed_scores)

        # 调整x轴范围
        ax.set_xlim(0, len(scores))

        return line, smoothed_line

    ani = FuncAnimation(fig, update, frames=max_test_ep, interval=100, blit=True)
    plt.show()

if __name__ == '__main__':
    global_model = ActorCritic()
    global_model.share_memory()

    processes = []
    for rank in range(n_train_processes + 1):  # + 1 for test process
        if rank == 0:
            p = mp.Process(target=test, args=(global_model,))
        else:
            p = mp.Process(target=train, args=(global_model, rank,))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()