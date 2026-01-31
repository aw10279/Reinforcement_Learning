# Reinforcement Learning Implementations

[English](#english) | [中文](#chinese)

---

<a name="english"></a>
## English

This repository contains implementations of classic reinforcement learning algorithms.

### Contents

1. **DQN.py** - Deep Q-Network Implementation
2. **sarsa.py** - SARSA Algorithm Implementation

### 1. Deep Q-Network (DQN.py)

#### Overview
Implements a Deep Q-Network agent for solving the CartPole-v0 environment from OpenAI Gym.

#### Features
- Experience replay buffer for stable training
- Epsilon-greedy exploration strategy
- Neural network with one hidden layer (20 neurons)
- Trained on CartPole-v0 balancing task

#### Hyperparameters
- `GAMMA = 0.9` - Discount factor for future rewards
- `INITIAL_EPSILON = 0.5` - Starting exploration rate
- `FINAL_EPSILON = 0.01` - Minimum exploration rate
- `REPLAY_SIZE = 10000` - Maximum replay buffer size
- `BATCH_SIZE = 32` - Minibatch size for training
- `EPISODE = 3000` - Total training episodes
- `STEP = 300` - Maximum steps per episode

#### How It Works
1. The agent interacts with the CartPole environment
2. Experiences (state, action, reward, next_state) are stored in a replay buffer
3. Random minibatches are sampled from the buffer for training
4. A neural network learns to predict Q-values for state-action pairs
5. Epsilon-greedy policy balances exploration and exploitation
6. Every 100 episodes, the agent is tested without exploration

#### Usage
```bash
python DQN.py
```

### 2. SARSA Algorithm (sarsa.py)

#### Overview
Implements the SARSA (State-Action-Reward-State-Action) algorithm for a windy gridworld problem.

#### Features
- Windy gridworld navigation problem
- Epsilon-greedy action selection
- Q-learning with on-policy updates
- Visualization of learning progress and optimal policy

#### Environment
- World size: 7x10 grid
- Start position: [3, 0]
- Goal position: [3, 7]
- Wind: Each column has different wind strength that pushes the agent upward

#### Hyperparameters
- `EPSILON = 0.1` - Exploration probability
- `ALPHA = 0.5` - Learning rate (step size)
- `REWARD = -1.0` - Reward for each step
- `episode_limit = 500` - Maximum training episodes

#### How It Works
1. Agent starts at position [3, 0]
2. Selects actions using epsilon-greedy policy
3. Wind affects movement by pushing agent upward
4. Q-values are updated using SARSA update rule:
   ```
   Q(s,a) ← Q(s,a) + α[r + Q(s',a') - Q(s,a)]
   ```
5. Generates a plot showing learning progress (episodes vs time steps)
6. Outputs the optimal policy as a grid of arrows (U/D/L/R)

#### Usage
```bash
python sarsa.py
```

This will generate:
- `sarsa.png` - Plot showing learning curve
- Console output with optimal policy grid

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.6+
- TensorFlow 1.15.x (for DQN)
- OpenAI Gym 0.18.0
- NumPy
- Matplotlib

### Key Differences: DQN vs SARSA

| Aspect | DQN | SARSA |
|--------|-----|-------|
| Algorithm Type | Off-policy (Q-learning) | On-policy |
| Function Approximation | Neural Network | Tabular Q-table |
| Experience Replay | Yes | No |
| Environment | Continuous state (CartPole) | Discrete state (Gridworld) |
| Exploration | Decaying epsilon-greedy | Fixed epsilon-greedy |

---

<a name="chinese"></a>
## 中文

本仓库包含经典强化学习算法的实现。

### 内容

1. **DQN.py** - 深度Q网络实现
2. **sarsa.py** - SARSA算法实现

### 1. 深度Q网络 (DQN.py)

#### 概述
实现了一个深度Q网络智能体，用于解决OpenAI Gym的CartPole-v0环境。

#### 功能特性
- 经验回放缓冲区，实现稳定训练
- ε-贪婪探索策略
- 单隐藏层神经网络（20个神经元）
- 在CartPole-v0平衡任务上训练

#### 超参数
- `GAMMA = 0.9` - 未来奖励的折扣因子
- `INITIAL_EPSILON = 0.5` - 初始探索率
- `FINAL_EPSILON = 0.01` - 最小探索率
- `REPLAY_SIZE = 10000` - 经验回放缓冲区最大容量
- `BATCH_SIZE = 32` - 训练的小批量大小
- `EPISODE = 3000` - 总训练回合数
- `STEP = 300` - 每回合最大步数

#### 工作原理
1. 智能体与CartPole环境交互
2. 经验（状态、动作、奖励、下一状态）存储在回放缓冲区中
3. 从缓冲区随机采样小批量数据进行训练
4. 神经网络学习预测状态-动作对的Q值
5. ε-贪婪策略平衡探索与利用
6. 每100回合测试一次智能体（无探索）

#### 使用方法
```bash
python DQN.py
```

### 2. SARSA算法 (sarsa.py)

#### 概述
实现了SARSA（状态-动作-奖励-状态-动作）算法，用于解决有风格世界问题。

#### 功能特性
- 有风格世界导航问题
- ε-贪婪动作选择
- 使用在线策略更新的Q学习
- 学习进度和最优策略的可视化

#### 环境
- 世界大小：7x10网格
- 起始位置：[3, 0]
- 目标位置：[3, 7]
- 风力：每列有不同的风力强度，会将智能体向上推

#### 超参数
- `EPSILON = 0.1` - 探索概率
- `ALPHA = 0.5` - 学习率（步长）
- `REWARD = -1.0` - 每步的奖励
- `episode_limit = 500` - 最大训练回合数

#### 工作原理
1. 智能体从位置[3, 0]开始
2. 使用ε-贪婪策略选择动作
3. 风力通过向上推动智能体来影响移动
4. 使用SARSA更新规则更新Q值：
   ```
   Q(s,a) ← Q(s,a) + α[r + Q(s',a') - Q(s,a)]
   ```
5. 生成显示学习进度的图表（回合数 vs 时间步数）
6. 输出最优策略网格（用箭头U/D/L/R表示）

#### 使用方法
```bash
python sarsa.py
```

这将生成：
- `sarsa.png` - 显示学习曲线的图表
- 控制台输出最优策略网格

### 安装

```bash
# 安装依赖
pip install -r requirements.txt
```

### 依赖要求
- Python 3.6+
- TensorFlow 1.15.x（用于DQN）
- OpenAI Gym 0.18.0
- NumPy
- Matplotlib

### 关键区别：DQN vs SARSA

| 方面 | DQN | SARSA |
|-----|-----|-------|
| 算法类型 | 离线策略（Q学习） | 在线策略 |
| 函数逼近 | 神经网络 | 表格Q表 |
| 经验回放 | 是 | 否 |
| 环境 | 连续状态（CartPole） | 离散状态（格世界） |
| 探索 | 衰减的ε-贪婪 | 固定的ε-贪婪 |

---

## Contributing / 贡献

Contributions are welcome! Please feel free to submit a Pull Request.

欢迎贡献！请随时提交Pull Request。

## License / 许可证

This project is open source and available under the MIT License.

本项目是开源的，采用MIT许可证。
