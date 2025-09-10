# dqn
off-policy
- $10000 epoch$ || $epsilon = max(0.01, 0.08 - 0.01 * (n\_epi / 200))$
![alt text](./image/dqn_1.png)

# reinforce
```python
learning_rate = 0.0002
gamma         = 0.98
MAX_EPISODES  = 10000
```
![alt text](./image/reinforce.png)
策略梯度算法属于基于策略（Policy-Based）的强化学习方法，核心是直接优化 “动作选择的概率分布”。在训练过程中，智能体需要主动探索不同动作（比如有时随机选左，有时随机选右），通过 “试错” 来学习最优策略。

这种 “探索” 会导致单局得分（蓝色曲线）波动极大：某一局可能因为随机选到好动作，得分突然变高；下一局又可能因为随机选到差动作，得分骤降 —— 从而形成**锯齿状**的原始分数曲线。

# actor—critic
![alt text](./image/AC.png)
在3000个episode后基本收敛
> 偶尔有波动的原因可能是critic过拟合？
我们惊喜的发现，稍微修改一下损失函数 
```python
if terminated:r = -20.0
```
score的收敛加快且训练更加稳定

# ppo
on-policy
![alt text](./image/ppo.png)
收敛更快？
> 调大K_epoch和T_horizon可以加速收敛

# ppo + lstm
在部分可观测的环境中，当前状态可能不包含足够的信息来做出最优决策。LSTM 能够通过记忆过去的观测值和动作，补充当前状态的信息，从而更好地处理这种部分可观测性
![alt text](./image/ppo+lstm.png)

# a3c (异步 优势 ac网络)
on-policy
## 特点
 - 代码启动了多个独立训练进程（n_train_processes个）和 1 个测试进程，所有进程并行运行
 -  所有进程共享一个global_model，但每个训练进程维护自己的local_model
 - 每个训练进程完成一段序列的交互后，独立计算梯度，并直接更新全局模型
## 优劣势
 - 能更高效地利用计算资源，同时通过异步更新避免了经验相关性过强的问题
 - 全局网络拿到新策略的时候，其他work还是老一套，这个时候也不好说旧的work传来的更新梯度有没有用

![alt text](./image/a3c.png)
> 目测效果不太行

# a2c（ 同步 优势 ac网络）
on-policy
## 特点
A2C 的训练逻辑是 “多线程 / 进程并行收集数据，统一同步更新全局模型”：

 - 步骤 1：启动多个 “数据收集器”（Worker），每个 Worker 使用当前最新的全局模型参数与环境交互，收集一批轨迹（状态、动作、回报）；
 - 步骤 2：所有 Worker 收集完数据后，统一将各自计算的 “局部梯度” 汇总到全局模型；
 - 步骤 3：全局模型基于 “所有 Worker 的梯度均值” 更新参数，更新后再将新参数同步给所有 Worker，开始下一轮数据收集。

这种 “同步机制” 的关键优势是：所有 Worker 计算梯度时，使用的是 “同一版本的模型参数”，不存在 “参数滞后”—— 不会出现 “Worker A 用旧参数算梯度，Worker B 用新参数算梯度” 的情况，梯度方向更一致，参数更新的 “步长和方向更稳定”，避免了参数在更新过程中出现 “跳变”
![alt text](./image/a2c.png)
>a2c的Score曲线自然更平滑

# ddpg
## 简单介绍
>deep deterministic policy gradient

off-policy

![alt text](./image/ddpg_image.png)
上图中actor - muNet   ||  critic - QNet

## 损失函数：
critic：TD - error

actor：$ -Q(s,\mu(s) ) $ 
> 要使最大化Q ，由于随后用梯度下降方法， 所以前面有负号

## 训练
ddpg需要四个网络（模型）
训练曲线较为稳定
```python
lr_mu = 5e-4
lr_q  = 1e-3
gamma = 0.99
batch_size = 32
buffer_limit = 50_000
tau = 0.005
```
![alt text](./image/ddpg.png)

# ppo-continuous
## 流程
![alt text](./image/ppo_continuous.png)
ppo模型用于连续动作场景：原来的pi网络改造成输出一个正态分布（$ \mu,\sigma $)
![alt text](./image/ppo_continuous_results.png)

# sac(soft Actor-critic)