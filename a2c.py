# a2c_gymnasium_liveplot.py
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import torch.multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# ----------------超参数----------------
n_train_processes = 5
learning_rate = 2e-4
update_interval = 5
gamma = 0.98
max_train_steps = 500000
PRINT_INTERVAL = update_interval * 10
PLOT_SMOOTH_LEN = 20          # 滑动平均窗口
# -------------------------------------

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 256)
        self.pi = nn.Linear(256, 2)
        self.v  = nn.Linear(256, 1)

    def policy(self, x, dim=1):
        return F.softmax(self.pi(F.relu(self.fc(x))), dim=dim)

    def value(self, x):
        return self.v(F.relu(self.fc(x)))


# ----------------子进程----------------
def worker(rank, master_end, worker_end):
    master_end.close()
    env = gym.make('CartPole-v1')
    while True:
        cmd, data = worker_end.recv()
        if cmd == 'step':
            obs, r, term, trunc, info = env.step(data)
            done = term or trunc
            if done:
                obs, _ = env.reset(seed=rank)
            worker_end.send((obs, r, done, info))
        elif cmd == 'reset':
            obs, _ = env.reset(seed=rank)
            worker_end.send(obs)
        elif cmd == 'close':
            worker_end.close()
            break
        else:
            raise NotImplementedError


# --------------并行环境管理器--------------
class ParallelEnv:
    def __init__(self, n):
        self.n = n
        self.closed = False
        self.waiting = False
        self.workers = []
        master_ends, worker_ends = zip(*[mp.Pipe() for _ in range(n)])
        self.master_ends = master_ends

        for rank, (me, we) in enumerate(zip(master_ends, worker_ends)):
            p = mp.Process(target=worker, args=(rank, me, we), daemon=True)
            p.start()
            self.workers.append(p)
            we.close()

    def step_async(self, actions):
        for me, a in zip(self.master_ends, actions):
            me.send(('step', a))
        self.waiting = True

    def step_wait(self):
        results = [me.recv() for me in self.master_ends]
        self.waiting = False
        obs, rew, done, info = zip(*results)
        return np.stack(obs), np.stack(rew), np.stack(done), info

    def reset(self):
        for me in self.master_ends:
            me.send(('reset', None))
        return np.stack([me.recv() for me in self.master_ends])

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def close(self):
        if self.closed:
            return
        if self.waiting:
            self.step_wait()
        for me in self.master_ends:
            me.send(('close', None))
        for w in self.workers:
            w.join()
        self.closed = True


# ----------------评估----------------
@torch.no_grad()
def test(step_idx, model):
    env = gym.make('CartPole-v1')
    score = 0.0
    num_ep = 10
    for _ in range(num_ep):
        obs, _ = env.reset()
        done = False
        while not done:
            prob = model.policy(torch.tensor(obs, dtype=torch.float32), dim=0)
            a = int(Categorical(prob).sample().item())
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            score += r
    env.close()
    avg_score = score / num_ep
    print(f'Step {step_idx:>6} | avg score {avg_score:.1f}')
    return avg_score


# ----------------实时画图----------------
class LivePlot:
    def __init__(self, smooth_window=PLOT_SMOOTH_LEN):
        self.x, self.y = [], []
        self.win = smooth_window
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.l_raw, = self.ax.plot([], [], label='raw score')
        self.l_smooth, = self.ax.plot([], [], label=f'smooth (win={self.win})')
        self.ax.set_xlabel('Training step')
        self.ax.set_ylabel('Average score')
        self.ax.legend()
        self.ax.grid(True)

    def update(self, step, score):
        self.x.append(step)
        self.y.append(score)
        self.l_raw.set_data(self.x, self.y)

        if len(self.y) >= self.win:
            smooth = np.convolve(self.y, np.ones(self.win)/self.win, mode='valid')
            self.l_smooth.set_data(self.x[self.win-1:], smooth)

        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def close(self):
        plt.ioff()
        plt.show()


def compute_target(v_final, r_lst, mask_lst):
    G = v_final.reshape(-1)
    td_target = []
    for r, mask in zip(r_lst[::-1], mask_lst[::-1]):
        G = r + gamma * G * mask
        td_target.append(G)
    return torch.tensor(td_target[::-1], dtype=torch.float32)


def main():
    mp.set_start_method('spawn', force=True)
    envs = ParallelEnv(n_train_processes)
    model = ActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    plotter = LivePlot()
    s = envs.reset()
    step_idx = 0

    while step_idx < max_train_steps:
        s_lst, a_lst, r_lst, mask_lst = [], [], [], []
        for _ in range(update_interval):
            prob = model.policy(torch.tensor(s, dtype=torch.float32))
            a = Categorical(prob).sample().numpy()
            s_prime, r, done, _ = envs.step(a)

            s_lst.append(s)
            a_lst.append(a)
            r_lst.append(r / 100.0)
            mask_lst.append(1 - done)

            s = s_prime
            step_idx += 1

        s_final = torch.tensor(s, dtype=torch.float32)
        with torch.no_grad():
            v_final = model.value(s_final).squeeze(-1).numpy()
        td_target = compute_target(v_final, r_lst, mask_lst)

        s_vec = torch.tensor(np.concatenate(s_lst), dtype=torch.float32)
        a_vec = torch.tensor(np.concatenate(a_lst), dtype=torch.int64).unsqueeze(1)
        td_vec = td_target.reshape(-1)
        advantage = td_vec - model.value(s_vec).squeeze(-1)

        pi = model.policy(s_vec, dim=1)
        pi_a = pi.gather(1, a_vec).squeeze(-1)
        loss = -(torch.log(pi_a) * advantage.detach()).mean() + \
               F.smooth_l1_loss(model.value(s_vec).squeeze(-1), td_vec)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step_idx % PRINT_INTERVAL == 0:
            avg_score = test(step_idx, model)
            plotter.update(step_idx, avg_score)

    envs.close()
    plotter.close()


if __name__ == '__main__':
    main()