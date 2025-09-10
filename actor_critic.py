# actor_critic_smooth_plot.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque

# -------------- 超参数 --------------
learning_rate = 0.0002
gamma = 0.98
n_rollout = 10
SMOOTH_WINDOW = 100          # 滑动平均窗口大小

# -------------- 绘图 --------------
plt.ion()
fig, ax = plt.subplots()
episodes, raw_scores, smooth_scores = [], [], []
raw_line,  = ax.plot([], [], alpha=0.3, label='Raw Score', color='tab:blue')
smooth_line, = ax.plot([], [], label=f'Smooth (window={SMOOTH_WINDOW})', color='tab:red')
ax.set_xlabel("Episode")
ax.set_ylabel("Score")
ax.legend()
ax.grid(True)

def update_plot(ep, sc):
    """更新 raw 和 smooth 曲线"""
    episodes.append(ep)
    raw_scores.append(sc)

    # 计算滑动平均
    if len(raw_scores) >= SMOOTH_WINDOW:
        smooth = np.mean(raw_scores[-SMOOTH_WINDOW:])
    else:
        smooth = np.mean(raw_scores)
    smooth_scores.append(smooth)

    # 更新数据
    raw_line.set_data(episodes, raw_scores)
    smooth_line.set_data(episodes, smooth_scores)

    # 坐标轴自适应
    ax.relim()
    ax.autoscale_view()
    fig.canvas.draw()
    fig.canvas.flush_events()

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.data = []
        self.fc1 = nn.Linear(4, 256)
        self.fc_pi = nn.Linear(256, 2)
        self.fc_v = nn.Linear(256, 1)
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    def pi(self, x, softmax_dim=0):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc_pi(x), dim=softmax_dim)

    def v(self, x):
        x = F.relu(self.fc1(x))
        return self.fc_v(x)

    def put_data(self, transition):
        self.data.append(transition)

    def make_batch(self):
        s_lst, a_lst, r_lst, s_prime_lst, done_lst = [], [], [], [], []
        for s, a, r, s_prime, done in self.data:
            s_lst.append(s)
            a_lst.append([a])
            r_lst.append([r / 100.0])
            s_prime_lst.append(s_prime)
            done_lst.append([0.0 if done else 1.0])
        self.data = []
        s_batch = torch.tensor(s_lst, dtype=torch.float32)
        a_batch = torch.tensor(a_lst, dtype=torch.int64)
        r_batch = torch.tensor(r_lst, dtype=torch.float32)
        sp_batch = torch.tensor(s_prime_lst, dtype=torch.float32)
        d_batch = torch.tensor(done_lst, dtype=torch.float32)
        return s_batch, a_batch, r_batch, sp_batch, d_batch

    def train_net(self):
        s, a, r, s_prime, done_mask = self.make_batch()
        td_target = r + gamma * self.v(s_prime) * done_mask
        delta = td_target - self.v(s)
        pi = self.pi(s, softmax_dim=1)
        loss = (-torch.log(pi.gather(1, a)) * delta.detach()
                + F.smooth_l1_loss(self.v(s), td_target.detach()))
        self.optimizer.zero_grad()
        loss.mean().backward()
        self.optimizer.step()

def main():
    env = gym.make('CartPole-v1')
    model = ActorCritic()
    print_interval = 20
    total_score = 0.0

    for n_epi in range(1, 10001):
        s, _ = env.reset()
        done = False
        episode_score = 0.0

        while not done:
            for _ in range(n_rollout):
                prob = model.pi(torch.from_numpy(s).float())
                a = Categorical(prob).sample().item()
                s_prime, r, terminated, truncated, _ = env.step(a)
                done = terminated or truncated
                if terminated:r = -20.0
                model.put_data((s, a, r, s_prime, done))
                s = s_prime
                episode_score += r
                if done:
                    break
            model.train_net()

        total_score += episode_score
        update_plot(n_epi, episode_score)

        if n_epi % print_interval == 0:
            avg = total_score / print_interval
            print(f"Episode {n_epi}, Avg score (last {print_interval}): {avg:.1f}")
            total_score = 0.0

    env.close()
    plt.ioff()
    plt.show()

if __name__ == '__main__':
    main()