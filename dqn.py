import gymnasium as gym
import collections
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Hyperparameters
learning_rate = 0.0001
gamma         = 0.999  # γ
buffer_limit  = 100000
batch_size    = 64
epi = 100000

class ReplayBuffer():
    def __init__(self):
        self.buffer = collections.deque(maxlen=buffer_limit)
    
    def put(self, transition):
        self.buffer.append(transition)
    
    def sample(self, n):
        mini_batch = random.sample(self.buffer, n)
        s_lst, a_lst, r_lst, s_prime_lst, done_mask_lst = [], [], [], [], [] 
        
        for transition in mini_batch:
            s, a, r, s_prime, done_mask = transition
            s_lst.append(s)
            a_lst.append([a])
            r_lst.append([r])
            s_prime_lst.append(s_prime)
            done_mask_lst.append([done_mask])

        # 使用 numpy.array 来提高效率
        s_tensor = torch.tensor(np.array(s_lst), dtype=torch.float)
        a_tensor = torch.tensor(np.array(a_lst))
        r_tensor = torch.tensor(np.array(r_lst))
        s_prime_tensor = torch.tensor(np.array(s_prime_lst), dtype=torch.float)
        done_mask_tensor = torch.tensor(np.array(done_mask_lst))
        
        return s_tensor, a_tensor, r_tensor, s_prime_tensor, done_mask_tensor
    
    def size(self):
        return len(self.buffer)

class Qnet(nn.Module):
    def __init__(self):
        super(Qnet, self).__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
      
    def sample_action(self, obs, epsilon):
        out = self.forward(obs)
        coin = random.random()
        if coin < epsilon:
            return random.randint(0,1)
        else: 
            return out.argmax().item()

def train(q, q_target, memory, optimizer, device):
    for i in range(10):
        s, a, r, s_prime, done_mask = memory.sample(batch_size)
        s = s.to(device)
        a = a.to(device)
        r = r.to(device)
        s_prime = s_prime.to(device)
        done_mask = done_mask.to(device)
        
        q_out = q(s)
        q_a = q_out.gather(1, a)
        max_q_prime = q_target(s_prime).max(1)[0].unsqueeze(1)
        target = r + gamma * max_q_prime * done_mask
        loss = F.smooth_l1_loss(q_a, target)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    env = gym.make('CartPole-v1')  
    q = Qnet().to(device)
    q_target = Qnet().to(device)
    q_target.load_state_dict(q.state_dict())
    memory = ReplayBuffer()

    print_interval = 100
    score = 0.0
    optimizer = optim.Adam(q.parameters(), lr=learning_rate)
    scores = []
    epsilons = []

    # 初始化实时更新的图表
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    line1, = ax1.plot([], [])
    line2, = ax2.plot([], [])
    ax1.set_title('Training Scores')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Score')
    ax2.set_title('Epsilon Values')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Epsilon')

    epsilon = 1.0  # 初始化 epsilon
    recent_scores_window = 100  # 用于性能检测的窗口大小

    for n_epi in range(epi):
        # 检查最近性能是否下降
        if len(scores) >= recent_scores_window * 2:
            recent_avg = np.mean(scores[-recent_scores_window:])
            prev_avg = np.mean(scores[-recent_scores_window*2:-recent_scores_window])
            recent_performance_deteriorated = recent_avg < prev_avg
        else:
            recent_performance_deteriorated = False

        if recent_performance_deteriorated:
            epsilon = min(1.0, epsilon + 0.1)
        else:
            decay_rate = 0.9998 if epsilon > 0.4 else 0.9999  # 当 epsilon 较高时，衰减更快
            epsilon = max(0.01, epsilon * decay_rate)
        epsilons.append(epsilon)
        s, _ = env.reset()
        done = False

        while not done:
            a = q.sample_action(torch.from_numpy(s).float().to(device), epsilon)
            s_prime, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            if terminated:r = -20.0
            done_mask = 0.0 if done else 1.0
            memory.put((s, a, r / 100.0, s_prime, done_mask)) # 满了自动覆盖
            s = s_prime

            score += r
            if done:
                break

        if memory.size() > 2000:
            train(q, q_target, memory, optimizer, device)

        if n_epi % print_interval == 0 and n_epi != 0:
            q_target.load_state_dict(q.state_dict())
            avg_score = score / print_interval
            scores.append(avg_score)
            print("n_episode :{}, score : {:.1f}, n_buffer : {}, eps : {:.1f}%".format(
                n_epi, avg_score, memory.size(), epsilon * 100))
            score = 0.0

        
        # 更新图表
        line1.set_data(range(len(scores)), scores)
        line2.set_data(range(len(epsilons)), epsilons)
        ax1.relim()
        ax1.autoscale_view()
        ax2.relim()
        ax2.autoscale_view()
        plt.draw()
        plt.pause(0.01)
        

    env.close()
    plt.ioff()
    plt.show()

    # 保存模型参数
    # torch.save(q.state_dict(), 'qnet.pth')
    # torch.save(q_target.state_dict(), 'qnet_target.pth')

if __name__ == '__main__':
    main()
    
"""
def main():
    env = gym.make('CartPole-v1')  
    q = Qnet()
    q_target = Qnet()
    q_target.load_state_dict(q.state_dict()) # q_target（目标网络）的参数与 q（主网络）的参数保持一致
    memory = ReplayBuffer()

    print_interval = 20
    score = 0.0  
    optimizer = optim.Adam(q.parameters(), lr=learning_rate)

    for n_epi in range(10000):
        epsilon = max(0.01, 0.08 - 0.01*(n_epi/200))
        s, _ = env.reset() 
        done = False

        while not done:
            a = q.sample_action(torch.from_numpy(s).float(), epsilon)      
            # 处理 step 返回值：将 terminated 和 truncated 合并为 done
            s_prime, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated  
            done_mask = 0.0 if done else 1.0
            memory.put((s,a,r/100.0,s_prime, done_mask))
            s = s_prime

            score += r
            if done:
                break
            
        if memory.size()>2000:
            train(q, q_target, memory, optimizer)

        if n_epi%print_interval==0 and n_epi!=0:
            q_target.load_state_dict(q.state_dict())
            print("n_episode :{}, score : {:.1f}, n_buffer : {}, eps : {:.1f}%".format(
                                                            n_epi, score/print_interval, memory.size(), epsilon*100))
            score = 0.0
    env.close()
"""
