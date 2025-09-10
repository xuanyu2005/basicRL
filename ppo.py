import collections
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt

# ---------------- 超参数 ----------------
learning_rate = 0.0005
gamma         = 0.98
lmbda         = 0.95
eps_clip      = 0.1
K_epoch       = 3
T_horizon     = 500
smooth_window = 50          # 平滑窗口
device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ---------------------------------------

class PPO(nn.Module):
    def __init__(self):
        super(PPO, self).__init__()
        self.data = []
        self.fc1   = nn.Linear(4, 256).to(device)
        self.fc_pi = nn.Linear(256, 2).to(device)
        self.fc_v  = nn.Linear(256, 1).to(device)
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
        s, a, r, s_prime, prob_a, done = [], [], [], [], [], []
        for trans in self.data:
            s.append(trans[0])
            a.append([trans[1]])
            r.append([trans[2]])
            s_prime.append(trans[3])
            prob_a.append([trans[4]])
            done.append([0] if trans[5] else [1])
        self.data = []
        return torch.tensor(s, dtype=torch.float32).to(device), \
               torch.tensor(a).to(device), \
               torch.tensor(r, dtype=torch.float32).to(device), \
               torch.tensor(s_prime, dtype=torch.float32).to(device), \
               torch.tensor(done, dtype=torch.float32).to(device), \
               torch.tensor(prob_a).to(device)

    def train_net(self):
        s, a, r, s_prime, done_mask, prob_a = self.make_batch()
        for _ in range(K_epoch):
            td_target = r + gamma * self.v(s_prime) * done_mask
            delta = (td_target - self.v(s)).detach().cpu().numpy()

            # GAE
            advantage, adv_list = 0.0, []
            for delta_t in reversed(delta):
                advantage = gamma * lmbda * advantage + delta_t[0]
                adv_list.append([advantage])
            adv_list.reverse()
            advantage = torch.tensor(adv_list, dtype=torch.float32).to(device)

            pi = self.pi(s, softmax_dim=1)
            pi_a = pi.gather(1, a)
            ratio = torch.exp(torch.log(pi_a + 1e-8) - torch.log(prob_a + 1e-8))

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantage
            loss = -torch.min(surr1, surr2) + F.smooth_l1_loss(self.v(s), td_target.detach())

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()


def main():
    env = gym.make('CartPole-v1')
    model = PPO()
    score, print_interval = 0.0, 20

    # 实时画图
    plt.ion()
    fig, ax = plt.subplots()
    line_raw,    = ax.plot([], [], alpha=0.3, color='gray', label='raw')
    line_smooth, = ax.plot([], [], color='red', label=f'smooth({smooth_window})')
    ax.legend()
    ax.set_xlabel('episode'); ax.set_ylabel('score')

    episode_scores = []
    smooth_scores = []
    smooth_buf = collections.deque(maxlen=smooth_window)

    for n_epi in range(10000):
        s, _ = env.reset()
        done, ep_score = False, 0
        while not done:
            for t in range(T_horizon):
                s_tensor = torch.from_numpy(s).float().unsqueeze(0).to(device)
                prob = model.pi(s_tensor, softmax_dim=1)
                a = Categorical(prob).sample().item()
                s_prime, r, terminated, truncated, info = env.step(a)
                done = terminated or truncated
                if terminated:r = -20.0
                model.put_data((s, a, r / 100.0, s_prime, prob[0, a].item(), done))
                s = s_prime
                score += r
                ep_score += r
                if done:
                    break
            model.train_net()

        # 更新曲线
        episode_scores.append(ep_score)
        smooth_buf.append(ep_score)
        if len(smooth_buf) >= smooth_window:
            smooth_val = sum(smooth_buf) / len(smooth_buf)
        else:
            smooth_val = sum(smooth_buf) / len(smooth_buf)
        smooth_scores.append(smooth_val)
        
        line_raw.set_data(range(1, len(episode_scores)+1), episode_scores)
        line_smooth.set_data(range(1, len(smooth_scores)+1), smooth_scores)
        
        ax.set_xlim(0, max(100, len(episode_scores)+20))
        ax.set_ylim(0, max(50, max(episode_scores)+20))
        fig.canvas.draw(); fig.canvas.flush_events()

        if n_epi % print_interval == 0 and n_epi != 0:
            print(f"episode {n_epi}, avg score: {score/print_interval:.1f}")
            score = 0.0

    plt.ioff(); plt.show()
    env.close()


if __name__ == '__main__':
    main()