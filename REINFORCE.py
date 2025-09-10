import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from collections import deque
import numpy as np

learning_rate = 0.0002
gamma         = 0.98
MAX_EPISODES  = 10000
PRINT_EVERY   = 20      # 每 N 个 episode 打印/刷新一次图
SMOOTH_WIN    = 100     # 平滑窗口大小

class Policy(nn.Module):
    def __init__(self):
        super(Policy, self).__init__()
        self.data = []
        self.fc1  = nn.Linear(4, 128)
        self.fc2  = nn.Linear(128, 2)
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.softmax(self.fc2(x), dim=0)
        return x

    def put_data(self, item):
        self.data.append(item)

    def train_net(self):
        G = 0
        self.optimizer.zero_grad()
        for r, prob in self.data[::-1]:
            G = r + gamma * G
            loss = -torch.log(prob) * G
            loss.backward()
        self.optimizer.step()
        self.data = []

class LivePlot:
    def __init__(self, smooth_window=100):
        self.raw_scores = []
        self.smooth_window = smooth_window
        plt.ion()                     # 打开交互模式
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Score")
        self.ax.set_title("Training Score Curve")
        self.ax.grid(True)
        self.line_raw,   = self.ax.plot([], [], alpha=0.3, color='gray', label='raw')
        self.line_smooth, = self.ax.plot([], [], color='red', label='smooth')
        self.ax.legend()

    def update(self, score):
        self.raw_scores.append(score)
        x = np.arange(1, len(self.raw_scores)+1)

        # 原始曲线
        self.line_raw.set_data(x, self.raw_scores)

        # 平滑曲线（滑动平均）
        if len(self.raw_scores) >= self.smooth_window:
            kernel = np.ones(self.smooth_window) / self.smooth_window
            smooth = np.convolve(self.raw_scores, kernel, mode='valid')
            self.line_smooth.set_data(x[self.smooth_window-1:], smooth)
        else:
            self.line_smooth.set_data([], [])

        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

def main():
    env  = gym.make('CartPole-v1')
    pi   = Policy()
    plot = LivePlot(smooth_window=SMOOTH_WIN)

    score_deque = deque(maxlen=PRINT_EVERY)  # 用于计算最近 PRINT_EVERY 局的平均

    for n_epi in range(1, MAX_EPISODES+1):
        s, _ = env.reset()
        score = 0
        done  = False

        while not done:
            prob = pi(torch.from_numpy(s).float())
            m    = Categorical(prob)
            a    = m.sample()
            s_prime, r, terminated, truncated, _ = env.step(a.item())
            pi.put_data((r, prob[a]))
            s = s_prime
            score += r
            if terminated or truncated:
                break

        pi.train_net()
        score_deque.append(score)
        plot.update(score)

        if n_epi % PRINT_EVERY == 0:
            avg = np.mean(score_deque)
            print(f"Episode {n_epi:5d} | Average Score (last {PRINT_EVERY}): {avg:.2f}")

    env.close()
    plt.ioff()
    plt.show()   

if __name__ == '__main__':
    main()