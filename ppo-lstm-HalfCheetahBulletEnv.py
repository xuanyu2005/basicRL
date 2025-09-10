"""
连续动作 PPO  on  HalfCheetahPyBulletEnv-v0
gymnasium 接口，已兼容旧 pybullet-gym
仅依赖：gymnasium, pybullet, torch, numpy, matplotlib
"""
import gymnasium as gym
import pybulletgym  # 触发注册
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# ---------------- 超参 ----------------
learning_rate = 3e-4
gamma = 0.99
lmbda = 0.95
eps_clip = 0.2
K_epoch = 10
T_horizon = 2048
mini_batch = 64
hidden_dim = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- 旧环境 → gymnasium 适配器 ----------------
class LegacyToGymnasium(gym.Env):
    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(self, legacy_env):
        super().__init__()
        self._env = legacy_env
        self.observation_space = legacy_env.observation_space
        self.action_space = legacy_env.action_space

    def reset(self, seed=None, options=None):
        obs = self._env.reset()
        return np.array(obs, dtype=np.float32), {}

    def step(self, action):
        obs, reward, done, info = self._env.step(action)
        return np.array(obs, dtype=np.float32), reward, done, False, info

    def render(self, mode="human"):
        return self._env.render(mode=mode)

    def close(self):
        self._env.close()


# ---------------- 网络 ----------------
class PPO(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.data = []

        # backbone
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        # 策略头（高斯）
        self.fc_pi_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_pi_logstd = nn.Parameter(torch.zeros(action_dim))

        # 价值头
        self.fc_v = nn.Linear(hidden_dim, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    # 策略网络
    def pi(self, x, hidden):
        x = torch.tanh(self.fc1(x))
        x = x.view(-1, 1, hidden_dim)
        x, hidden_new = self.lstm(x, hidden)
        mean = self.fc_pi_mean(x).squeeze(1)
        logstd = self.fc_pi_logstd.expand_as(mean)
        return mean, logstd, hidden_new

    # 价值网络
    def v(self, x, hidden):
        x = torch.tanh(self.fc1(x))
        x = x.view(-1, 1, hidden_dim)
        x, hidden_new = self.lstm(x, hidden)
        return self.fc_v(x).squeeze(1), hidden_new

    def put_data(self, transition):
        self.data.append(transition)

    # 构造 batch
    def make_batch(self):
        s, a, r, s_prime, logprob, done, h_in, h_out = [], [], [], [], [], [], [], []
        for item in self.data:
            s.append(item[0])
            a.append(item[1])
            r.append(item[2])
            s_prime.append(item[3])
            logprob.append(item[4])
            done.append(item[5])
            h_in.append(item[6])
            h_out.append(item[7])
        self.data = []
        return (torch.tensor(s, dtype=torch.float).to(device),
                torch.tensor(a, dtype=torch.float).to(device),
                torch.tensor(r, dtype=torch.float).to(device),
                torch.tensor(s_prime, dtype=torch.float).to(device),
                torch.tensor(logprob, dtype=torch.float).to(device),
                torch.tensor(done, dtype=torch.float).to(device),
                h_in[0], h_out[0])

    # PPO 更新
    def train_net(self, reward_norm):
        s, a, r, s_prime, old_logprob, done, (h1_in, h2_in), (h1_out, h2_out) = self.make_batch()
        h_in_detach = (h1_in.detach(), h2_in.detach())
        h_out_detach = (h1_out.detach(), h2_out.detach())

        # reward 标准化
        r = (r - reward_norm.mean) / (reward_norm.std + 1e-8)

        # 计算 target 和 advantage
        with torch.no_grad():
            v_prime, _ = self.v(s_prime, h_out_detach)
            td_target = r + gamma * v_prime * (1 - done)
            v_s, _ = self.v(s, h_in_detach)
            delta = td_target - v_s
        advantage, adv = [], 0.0
        for dlt, dm in zip(reversed(delta.cpu().numpy()), reversed(done.cpu().numpy())):
            adv = gamma * lmbda * adv * (1 - dm) + dlt
            advantage.append(adv)
        advantage.reverse()
        advantage = torch.tensor(advantage, dtype=torch.float).to(device)

        # 多 epoch mini-batch
        idx_all = np.arange(len(s))
        for _ in range(K_epoch):
            np.random.shuffle(idx_all)
            for start in range(0, len(s), mini_batch):
                idx = idx_all[start:start + mini_batch]
                mean, logstd, _ = self.pi(s[idx], h_in_detach)
                dist = Normal(mean, logstd.exp())
                new_logprob = dist.log_prob(a[idx]).sum(1)
                ratio = torch.exp(new_logprob - old_logprob[idx])

                surr1 = ratio * advantage[idx]
                surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantage[idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                v_s_batch, _ = self.v(s[idx], h_in_detach)
                value_loss = F.smooth_l1_loss(v_s_batch, td_target[idx])

                loss = policy_loss + value_loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()


# ---------------- running moments ----------------
class RewardNormalizer:
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0
        self.n = 0

    def update(self, rewards):
        for r in rewards:
            self.n += 1
            delta = r - self.mean
            self.mean += delta / self.n
            delta2 = r - self.mean
            self.std = np.sqrt(((self.std ** 2) * (self.n - 1) + delta * delta2) / self.n)
            if self.n < 2:
                self.std = 1.0


# ---------------- 训练 ----------------
def main():
    raw = gym.make("HalfCheetahPyBulletEnv-v0",
               disable_env_checker=True)  # 删掉 apply_api_compatibility
    env = LegacyToGymnasium(raw)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    model = PPO(state_dim, action_dim).to(device)
    reward_norm = RewardNormalizer()

    score_deque = deque(maxlen=100)
    raw_scores, smooth_scores = [], []

    plt.ion()
    fig, ax = plt.subplots()
    line1, = ax.plot([], [], label='raw')
    line2, = ax.plot([], [], label='smooth(100)')
    ax.legend(); ax.grid()

    total_steps = 0
    for n_epi in range(2000):
        h_out = (torch.zeros(1, 1, hidden_dim).to(device),
                 torch.zeros(1, 1, hidden_dim).to(device))
        s, _ = env.reset()
        done = False
        episode_r = 0

        while not done:
            h_in = h_out
            with torch.no_grad():
                s_tensor = torch.from_numpy(s).float().unsqueeze(0).to(device)
                mean, logstd, h_out = model.pi(s_tensor, h_in)
                dist = Normal(mean, logstd.exp())
                a = dist.sample()
                logprob = dist.log_prob(a).sum(1, keepdim=True)
                a = torch.tanh(a)  # 压缩到 [-1,1]
                a_np = a.cpu().numpy()[0]

            s_prime, r, terminated, truncated, _ = env.step(a_np)
            done = terminated or truncated
            model.put_data((s, a_np, r, s_prime, logprob.item(), done, h_in, h_out))
            s = s_prime
            episode_r += r
            total_steps += 1

            if total_steps % T_horizon == 0:
                reward_norm.update(np.array([tr[2] for tr in model.data]))
                model.train_net(reward_norm)

        score_deque.append(episode_r)
        raw_scores.append(episode_r)
        smooth_scores.append(np.mean(score_deque))

        line1.set_data(range(1, n_epi + 2), raw_scores)
        line2.set_data(range(1, n_epi + 2), smooth_scores)
        ax.relim(); ax.autoscale_view()
        plt.pause(0.001)

        if (n_epi + 1) % 10 == 0:
            print(f'episode {n_epi + 1}, raw={episode_r:.1f}, smooth={smooth_scores[-1]:.1f}')

    plt.ioff()
    plt.show()
    env.close()


if __name__ == '__main__':
    main()