"""
DDPG + Pendulum-v1  实时可视化得分
运行时直接弹窗，紫色散点=原始得分，蓝色粗线=50局平滑
"""
import gymnasium as gym, random, collections, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import matplotlib.pyplot as plt
import math, collections

# ---------- 超参 ----------
lr_mu = 5e-4
lr_q  = 1e-3
gamma = 0.99
batch_size = 32
buffer_limit = 50_000
tau = 0.005
SMOOTH_WIN = 50          # 平滑窗口
SHOW_PHY_EVERY = 200
# --------------------------

class ReplayBuffer:
    def __init__(self):
        self.buffer = collections.deque(maxlen=buffer_limit)
    def put(self, transition):
        self.buffer.append(transition)
    def sample(self, n):
        mini_batch = random.sample(self.buffer, n)
        s, a, r, s_, done = zip(*mini_batch)
        return (torch.tensor(np.array(s), dtype=torch.float32),
                torch.tensor(np.array(a), dtype=torch.float32).unsqueeze(1),   # ← 这里
                torch.tensor(r, dtype=torch.float32).unsqueeze(1),
                torch.tensor(np.array(s_), dtype=torch.float32),
                torch.tensor(done, dtype=torch.float32).unsqueeze(1))
    def size(self):
        return len(self.buffer)

class MuNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3,128)
        self.fc2 = nn.Linear(128,64)
        self.fc_mu = nn.Linear(64,1)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return 2 * torch.tanh(self.fc_mu(x))          # [-2,2]

class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_s = nn.Linear(3,64)
        self.fc_a = nn.Linear(1,64)
        self.fc_q = nn.Linear(128,32)
        self.fc_out = nn.Linear(32,1)
    def forward(self, x, a):
        h1 = F.relu(self.fc_s(x))
        h2 = F.relu(self.fc_a(a))
        cat = torch.cat([h1,h2], 1)
        return self.fc_out(F.relu(self.fc_q(cat)))

class OrnsteinUhlenbeckNoise:
    def __init__(self, mu):
        self.theta, self.dt, self.sigma = 0.1, 0.01, 0.1
        self.mu = mu
        self.x = np.zeros_like(mu)
    def __call__(self):
        self.x += self.theta*(self.mu - self.x)*self.dt + \
                  self.sigma*np.sqrt(self.dt)*np.random.normal(size=self.mu.shape)
        return self.x

def soft_update(net, net_target):
    for p, p_t in zip(net.parameters(), net_target.parameters()):
        p_t.data.copy_(p_t.data * (1-tau) + p.data * tau)

def train(mu, mu_t, q, q_t, memory, q_opt, mu_opt):
    s, a, r, s_, done = memory.sample(batch_size)
    with torch.no_grad():
        target = r + gamma * q_t(s_, mu_t(s_)) * (1 - done)   
    q_loss = F.smooth_l1_loss(q(s, a), target)
    q_opt.zero_grad()
    q_loss.backward()
    q_opt.step()

    mu_loss = -q(s, mu(s)).mean()
    mu_opt.zero_grad()
    mu_loss.backward()
    mu_opt.step()

class RenderStub:
    def __init__(self):
        self.state_queue = collections.deque(maxlen=1)
        self.fig, self.ax = plt.subplots(figsize=(3,3))
        self.ax.set_xlim(-2.2, 2.2); self.ax.set_ylim(-2.2, 2.2)
        self.ax.set_aspect('equal'); self.ax.grid(True)
        self.line, = self.ax.plot([], [], 'o-', lw=3, color='tab:red')
        self.title = self.ax.set_title('Pendulum-v1 实时')
        plt.ion(); plt.show(block=False)

    def update(self, s):
        self.state_queue.append(s)

    def refresh(self):
        if self.state_queue:
            s = self.state_queue[-1]
            cos_th, sin_th = s[0], s[1]
            th = math.atan2(sin_th, cos_th)
            x, y = sin_th, cos_th
            self.line.set_data([0, x], [0, y])
            self.title.set_text(f'θ={th*180/np.pi:+6.1f}°')
            self.fig.canvas.draw_idle(); self.fig.canvas.flush_events()

    def close(self):
        plt.close(self.fig)

# ---------------- 训练主循环 ----------------
def main():
    env = gym.make('Pendulum-v1', max_episode_steps=200, render_mode=None)
    env = gym.wrappers.Autoreset(env)

    memory = ReplayBuffer()
    mu, mu_t = MuNet(), MuNet()
    q, q_t   = QNet(), QNet()
    mu_t.load_state_dict(mu.state_dict())
    q_t.load_state_dict(q.state_dict())
    mu_opt = optim.Adam(mu.parameters(), lr=lr_mu)
    q_opt  = optim.Adam(q.parameters(),  lr=lr_q)
    noise  = OrnsteinUhlenbeckNoise(mu=np.zeros(1))

    # 得分曲线窗口
    plt.ion()
    fig, ax = plt.subplots(figsize=(6,4))
    ax.set_xlabel('episode'); ax.set_ylabel('score'); ax.grid(True)
    line_raw,  = ax.plot([], [], alpha=0.3, color='purple', label='raw')
    line_smooth, = ax.plot([], [], lw=2, color='C0', label=f'smooth({SMOOTH_WIN})')
    ax.legend()
    raw_scores = []

    renderer = None   # ✅ 初始不建窗口

    for n_epi in range(10000):
        s, _ = env.reset()
        episode_r = 0
        for t in range(200):
            a = mu(torch.from_numpy(s).float()).item() + noise()[0]
            s_p, r, ter, tru, _ = env.step(np.array([a], dtype=np.float32))
            memory.put((s, a, r/100.0, s_p, ter or tru))
            episode_r += r
            s = s_p

            # ✅ 只在需要时刷新物理窗口
            if renderer is not None:
                renderer.update(s)
                renderer.refresh()

            if ter or tru:
                break

        raw_scores.append(episode_r)

        # 得分曲线刷新
        x = np.arange(1, len(raw_scores)+1)
        line_raw.set_data(x, raw_scores)
        smooth = [np.mean(raw_scores[max(0, i-SMOOTH_WIN+1):i+1]) for i in range(len(raw_scores))]
        line_smooth.set_data(x, smooth)
        ax.set_xlim(0, len(raw_scores)+50)
        ax.set_ylim(min(raw_scores)-100, max(smooth)+100)
        plt.pause(0.001)

        # ✅ 按需创建/销毁物理窗口
        if n_epi % SHOW_PHY_EVERY == 0:
            if renderer is None:
                renderer = RenderStub()
        else:
            if renderer is not None:
                renderer.close()
                renderer = None

        if memory.size() > 2000:
            for _ in range(10):
                train(mu, mu_t, q, q_t, memory, q_opt, mu_opt)
                soft_update(mu, mu_t); soft_update(q, q_t)

        if n_epi % 20 == 0 and n_epi:
            print(f'episode {n_epi},  avg score(20): {np.mean(raw_scores[-20:]):.1f}')

    env.close()
    if renderer is not None:
        renderer.close()
    plt.ioff(); plt.show()

if __name__ == '__main__':
    main()