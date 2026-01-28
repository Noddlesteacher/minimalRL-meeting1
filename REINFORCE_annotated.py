"""
REINFORCE 算法实现 - CartPole环境
===================================================

算法核心概念：
1. Policy Gradient: 直接优化策略π(a|s)，而不是学习价值函数
2. Monte Carlo: 使用完整episode的回报进行更新
3. On-policy: 使用当前策略收集的数据进行训练
4. Stochastic Policy: 策略输出动作的概率分布

创新点：
- 直接参数化策略（不需要Q函数）
- 使用梯度上升最大化期望回报
- 简单但方差大

作者：minimalRL
环境：CartPole-v1 (平衡杆子游戏)
"""

import gymnasium as gym      # OpenAI Gym - 强化学习环境库
import torch                # PyTorch深度学习框架
import torch.nn as nn       # 神经网络模块
import torch.nn.functional as F  # 激活函数
import torch.optim as optim # 优化器
from torch.distributions import Categorical  # 用于采样离散动作
import matplotlib.pyplot as plt  # 绘图库

# ============================================================================
# 超参数设置 (Hyperparameters)
# ============================================================================
learning_rate = 0.0002   # 学习率α: 控制策略更新的步长
                         # 0.0002比DQN更小，因为policy gradient方差大
                         
gamma = 0.98             # 折扣因子γ: 控制对未来奖励的重视程度
                         # 与DQN相同，都是0.98

# ============================================================================
# Policy Network (策略网络)
# ============================================================================
class Policy(nn.Module):
    """
    策略网络 - REINFORCE的核心
    
    网络结构:
        输入层: 4维 (CartPole的状态)
        隐藏层: 128个神经元 + ReLU激活
        输出层: 2维 (两个动作的概率: P(左), P(右))
        + Softmax确保输出是概率分布 (和为1)
    
    功能:
        π(a|s) = 在状态s时选择动作a的概率
    
    与DQN的Q网络区别:
        DQN:  输出Q值 (确定性) → argmax选动作
        REINFORCE: 输出概率 (随机性) → 采样选动作
    """
    
    def __init__(self):
        """初始化策略网络"""
        super(Policy, self).__init__()
        
        # 存储一个episode内的所有(奖励, 动作概率)对
        # 格式: [(r1, prob1), (r2, prob2), ..., (rT, probT)]
        self.data = []
        
        # 网络层定义
        self.fc1 = nn.Linear(4, 128)    # 全连接层1: 4 → 128
        self.fc2 = nn.Linear(128, 2)    # 输出层: 128 → 2
        
        # 优化器（Adam）
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
    def forward(self, x):
        """
        前向传播 - 计算动作概率分布
        
        参数:
            x: 状态tensor [4]
        
        返回:
            概率分布 [2] - [P(左), P(右)]
            满足: P(左) + P(右) = 1
        """
        x = F.relu(self.fc1(x))      # 隐藏层 + ReLU激活
        x = F.softmax(self.fc2(x), dim=0)  # Softmax确保输出是概率
        # 注意：这里用softmax，不是DQN的直接输出
        return x
      
    def put_data(self, item):
        """
        存储当前步的(奖励, 动作概率)
        
        参数:
            item: (r, prob) 元组
                r: 当前步的奖励
                prob: 执行的动作的概率 π(a|s)
        
        作用:
            收集一个episode内的所有数据
            episode结束后统一训练
        """
        self.data.append(item)
        
    def train_net(self):
        """
        训练策略网络 - REINFORCE算法核心
        
        算法步骤:
            1. 从后往前计算每步的累积回报 G_t
            2. 计算策略梯度: ∇log π(a|s) × G_t
            3. 反向传播更新参数
        
        关键公式:
            ∇J(θ) = E[∇log π(a|s) × G_t]
            
        Monte Carlo方法:
            使用完整episode的回报 G_t
            不需要bootstrap（不依赖价值函数估计）
        """
        R = 0  # 累积回报，从后往前计算
        self.optimizer.zero_grad()  # 清空梯度
        
        # 关键：从后往前遍历 (reversed)
        # 这样可以递推计算 G_t = r_t + γ×r_{t+1} + γ²×r_{t+2} + ...
        for r, prob in self.data[::-1]:
            # 递推计算累积回报 G_t
            # R = r_t + γ × (r_{t+1} + γ × (r_{t+2} + ...))
            R = r + gamma * R
            
            # REINFORCE损失函数（实际是负的，因为要最大化）
            # loss = -log π(a_t|s_t) × G_t
            # 梯度上升 = 梯度下降的负数
            loss = -torch.log(prob) * R
            
            # 反向传播（累积梯度）
            loss.backward()
        
        # 更新参数（一次性更新整个episode的梯度）
        self.optimizer.step()
        
        # 清空数据，准备下一个episode
        self.data = []

# ============================================================================
# 主函数
# ============================================================================
def main():
    """
    主训练循环
    
    流程:
        1. 初始化环境和策略网络
        2. 3000个episodes训练
        3. 每个episode:
           - 用当前策略收集完整轨迹
           - 存储(r, π(a|s))对
           - episode结束后训练网络
        4. 绘制学习曲线
    
    与DQN的区别:
        - DQN: 每步都可以训练（off-policy）
        - REINFORCE: 必须等episode结束（on-policy）
    """
    
    # ========== 初始化 ==========
    env = gym.make('CartPole-v1')  # 创建环境
    pi = Policy()                   # 创建策略网络
    score = 0.0                     # 累积得分
    print_interval = 20             # 打印间隔
    score_history = []              # 记录学习曲线
    
    # ========== 训练循环 ==========
    for n_epi in range(3000):
        # 重置环境，开始新episode
        s, _ = env.reset()
        done = False
        truncated = False  # CartPole达到500步会truncate
        
        # ========== Episode循环（收集数据）==========
        # 关键：必须完整跑完一个episode才能训练
        while not (done or truncated):
            # 1. 计算动作概率分布
            prob = pi(torch.from_numpy(s).float())  # [P(左), P(右)]
            
            # 2. 根据概率分布采样动作（随机策略）
            m = Categorical(prob)  # 创建分类分布
            a = m.sample()         # 采样动作（0或1）
            # 注意：这里不是argmax，是采样！
            # 即使P(左)=0.8, P(右)=0.2，也有20%概率选右
            
            # 3. 执行动作，观察结果
            s_prime, r, done, truncated, info = env.step(a.item())
            
            # 4. 存储(奖励, 动作概率)对
            # prob[a]：执行的动作a的概率 π(a|s)
            pi.put_data((r, prob[a]))
            
            # 5. 移动到下一状态
            s = s_prime
            
            # 6. 累积得分
            score += r
            
        # ========== Episode结束，训练网络 ==========
        # 关键：一个episode的所有数据收集完毕，现在训练
        pi.train_net()
        
        # ========== 打印进度 ==========
        if n_epi % print_interval == 0 and n_epi != 0:
            avg_score = score / print_interval
            print("# of episode :{}, avg score : {}".format(n_epi, avg_score))
            score_history.append(avg_score)
            score = 0.0
            
    env.close()
    
    # ========== 绘制学习曲线 ==========
    plt.figure()
    plt.plot(range(0, 3000, 20)[1:], score_history)
    plt.xlabel('Episode')
    plt.ylabel('Average Score')
    plt.title('REINFORCE Learning Curve')
    plt.savefig('reinforce_learning_curve.png')
    print("Plot saved to reinforce_learning_curve.png")

# ============================================================================
# 程序入口
# ============================================================================
if __name__ == '__main__':
    main()

"""
================================================================================
老师可能的提问及答案 (Meeting Q&A Preparation)
================================================================================

【问题1】REINFORCE和DQN有什么本质区别？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
核心区别：学习的对象不同

DQN (Value-based):
- 学习Q函数：Q(s,a) = 状态-动作价值
- 策略是隐式的：π(s) = argmax_a Q(s,a)
- 输出：Q值（确定性数值）
- 选择动作：argmax（确定性，但用ε-greedy探索）

REINFORCE (Policy-based):
- 直接学习策略：π(a|s) = 动作概率
- 没有价值函数
- 输出：概率分布（随机性）
- 选择动作：采样（随机策略）

具体对比：
┌────────────────┬──────────────┬──────────────────┐
│                │ DQN          │ REINFORCE        │
├────────────────┼──────────────┼──────────────────┤
│ 网络输出       │ Q(s,左)=5.0  │ P(左)=0.7        │
│                │ Q(s,右)=3.0  │ P(右)=0.3        │
├────────────────┼──────────────┼──────────────────┤
│ 选择动作       │ argmax → 左  │ 采样 → 70%选左   │
├────────────────┼──────────────┼──────────────────┤
│ 策略类型       │ 确定性       │ 随机性           │
├────────────────┼──────────────┼──────────────────┤
│ 目标函数       │ Q值准确      │ 期望回报最大     │
├────────────────┼──────────────┼──────────────────┤
│ 更新方式       │ TD learning  │ Policy Gradient  │
└────────────────┴──────────────┴──────────────────┘

代码体现：
DQN第68行： q_out = q(s)  # Q值
           a = q_out.argmax()  # argmax选择

REINFORCE第53行： prob = pi(s)  # 概率
                 a = Categorical(prob).sample()  # 采样


【问题2】为什么REINFORCE要用softmax，而DQN不用？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
输出的含义不同

DQN的输出（Q值）：
- Q(s,左) = 5.0, Q(s,右) = 3.0
- 含义：选择左/右的"价值"
- 不需要是概率（不需要和为1）
- 用于比较：哪个更大

代码：
x = self.fc3(x)  # 直接输出，无激活函数
return x         # [5.0, 3.0]

REINFORCE的输出（概率）：
- P(左) = 0.7, P(右) = 0.3
- 含义：选择左/右的"概率"
- 必须是有效概率分布：
  * 每个概率 ≥ 0
  * 所有概率和 = 1
- 用于采样

代码：
x = F.softmax(self.fc2(x), dim=0)  # Softmax激活
return x  # [0.7, 0.3]，确保和为1

Softmax的作用：
输入：[2.0, 1.0]（任意实数）
输出：[exp(2)/(exp(2)+exp(1)), exp(1)/(exp(2)+exp(1))]
    = [0.73, 0.27]（有效概率）

如果REINFORCE不用softmax：
→ 输出可能是[5.0, -2.0]
→ 不是概率（负数，和≠1）
→ 无法采样


【问题3】为什么要从后往前计算回报R？(第100行)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
为了高效计算累积回报 G_t

累积回报定义：
G_t = r_t + γ×r_{t+1} + γ²×r_{t+2} + ... + γ^{T-t}×r_T

方法1：从前往后（低效）
for t in range(T):
    G[t] = 0
    for k in range(t, T):
        G[t] += gamma**(k-t) * r[k]
# 时间复杂度：O(T²)

方法2：从后往前（高效）
R = 0
for t in range(T-1, -1, -1):  # 反向遍历
    R = r[t] + gamma * R
    G[t] = R
# 时间复杂度：O(T)

具体例子：
假设episode有3步，奖励[r1=1, r2=2, r3=3]，γ=0.9

从后往前计算：
步骤3: R = 0
       R = r3 + γ×R = 3 + 0.9×0 = 3.0
       G3 = 3.0

步骤2: R = 3.0
       R = r2 + γ×R = 2 + 0.9×3.0 = 4.7
       G2 = 4.7

步骤1: R = 4.7
       R = r1 + γ×R = 1 + 0.9×4.7 = 5.23
       G1 = 5.23

验证：
G1 = 1 + 0.9×2 + 0.81×3 = 1 + 1.8 + 2.43 = 5.23 ✓

代码体现：
第100行：for r, prob in self.data[::-1]:
         # [::-1] 是Python的反向切片
         # 从后往前遍历

第104行：R = r + gamma * R
         # 递推公式


【问题4】为什么REINFORCE的loss是负数？(第109行)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
因为我们要做梯度上升，而PyTorch做的是梯度下降

REINFORCE目标：
最大化期望回报 J(θ) = E[G_t]

策略梯度定理：
∇J(θ) = E[∇log π(a|s) × G_t]

梯度上升（我们想要的）：
θ_new = θ_old + α × ∇J(θ)
      = θ_old + α × E[∇log π × G_t]

但PyTorch的optimizer.step()做的是梯度下降：
θ_new = θ_old - α × ∇L(θ)

如何转换？
梯度上升 最大化J(θ)
= 梯度下降 最小化-J(θ)

所以定义loss = -J(θ)：
loss = -log π(a|s) × G_t
       ↑ 负号在这里

梯度下降：
θ_new = θ_old - α × ∇(-log π × G_t)
      = θ_old + α × ∇(log π × G_t)
      ↑ 等价于梯度上升！

代码：
第109行：loss = -torch.log(prob) * R
         # 负号让梯度下降变成梯度上升

如果去掉负号：
loss = torch.log(prob) * R
→ 梯度下降会最小化回报
→ 策略会越来越差！


【问题5】为什么REINFORCE是on-policy，而DQN是off-policy？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
策略梯度的数学推导要求数据来自当前策略

REINFORCE的梯度公式：
∇J(θ) = E_{τ~π_θ} [∇log π_θ(a|s) × G_t]
          ↑
      轨迹τ必须来自当前策略π_θ！

为什么？
推导过程假设：
p(τ|θ) = p(s0) × Π π_θ(a_t|s_t) × p(s_{t+1}|s_t,a_t)
                  ↑
              必须是π_θ

如果用旧策略π_old收集的数据：
→ p(τ|θ_old) ≠ p(τ|θ_current)
→ 梯度估计有偏
→ 更新不正确

具体例子：
当前策略π: P(左)=0.7, P(右)=0.3
旧策略收集的数据：在P(左)=0.5时选了左

用REINFORCE更新：
loss = -log π(左|s) × G
     = -log(0.7) × G  ← 用的是当前策略的概率
但数据是用0.5的概率收集的！
→ 梯度估计有偏

DQN为什么可以off-policy？
Q-learning的更新：
Q(s,a) ← r + γ max Q(s',a')
              ↑
          不依赖收集数据的策略！

更新只看：
- (s,a,r,s') 这个转移
- 不管这个转移是怎么产生的

代码体现：
REINFORCE：
第95-119行：collect episode → train
           数据用完就丢弃
           下个episode用新策略

DQN：
第103行：memory.put()  # 存到buffer
第111行：memory.sample()  # 随机采样，可能是旧数据


【问题6】REINFORCE的方差为什么很大？如何改进？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
方差大的原因：

1. Monte Carlo估计
   使用完整episode的回报 G_t
   → 依赖所有未来奖励
   → 方差随episode长度累积

   例如：
   G_t = r_t + γr_{t+1} + ... + γ^{T-t}r_T
   → 每个r都是随机的
   → T越大，方差越大

2. 单episode更新
   每个episode只更新一次
   → 样本量小
   → 估计不稳定

改进方法：

1. 引入Baseline（最常用）
   ∇J = E[∇log π × (G_t - b)]
   
   常用baseline: b = V(s_t)
   → Actor-Critic方法就是这个思想
   
   为什么有效？
   - 降低方差（减去均值）
   - 不改变期望（梯度无偏）

2. 使用优势函数（Advantage）
   A(s,a) = Q(s,a) - V(s)
   = G_t - V(s_t)
   
   → A2C, A3C算法

3. 增加训练样本
   - 并行环境
   - 增加episodes

代码改进示例（加baseline）：
def train_net(self, baseline_net):
    R = 0
    for r, prob, state in self.data[::-1]:
        R = r + gamma * R
        baseline = baseline_net(state)  # V(s)
        advantage = R - baseline        # A = G - V
        loss = -torch.log(prob) * advantage
        loss.backward()

当前代码的问题：
第109行：loss = -torch.log(prob) * R
         # 没有baseline，方差大
         # 训练可能不稳定


【问题7】为什么REINFORCE需要3000 episodes，而DQN只需要2000？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
REINFORCE学习效率低的原因

1. On-policy数据效率低
   每个episode的数据只用一次
   不能像DQN那样重复使用
   
   DQN: 50000条数据可以用很多次
   REINFORCE: 每episode数据用一次就丢

2. 高方差需要更多样本
   Monte Carlo方差大
   →需要更多episodes平均
   →才能得到稳定的梯度

3. 每episode只更新一次
   DQN: 每episode训练很多次（10×很多步）
   REINFORCE: 每episode只训练一次
   
   训练次数对比：
   DQN: 2000 episodes × 平均150步 × 10次 = 300万次更新
   REINFORCE: 3000 episodes × 1次 = 3000次更新

4. 学习曲线更抖动
   看学习曲线会发现：
   REINFORCE: 上下波动大
   DQN: 相对平滑

数值对比：
┌──────────────┬─────────┬────────────┐
│              │ DQN     │ REINFORCE  │
├──────────────┼─────────┼────────────┤
│ Episodes     │ 2000    │ 3000       │
│ 数据复用     │ 多次    │ 一次       │
│ Buffer       │ 50000   │ 无         │
│ 方差         │ 中等    │ 高         │
│ 收敛速度     │ 快      │ 慢         │
└──────────────┴─────────┴────────────┘

代码体现：
REINFORCE第126行：for n_epi in range(3000)
DQN第93行：for n_epi in range(2000)


【问题8】采样动作（Categorical.sample()）和argmax有什么区别？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
完全不同的选择方式

策略输出：P(左) = 0.7, P(右) = 0.3

方法1：argmax（确定性）
a = prob.argmax()
→ 总是选左（概率大的）
→ 100%确定

方法2：sample（随机性）
m = Categorical(prob)
a = m.sample()
→ 70%选左，30%选右
→ 随机选择

具体过程：
sample()内部实现：
1. 生成随机数 u ~ Uniform(0,1)
2. 如果 u < 0.7 → 选左
   否则 → 选右

模拟100次：
argmax: [左,左,左,左,...,左] (100次都是左)
sample: [左,左,右,左,左,右,左,...] (约70次左，30次右)

为什么REINFORCE要用sample？

1. 探索性
   即使某个动作概率小，也有机会尝试
   → 自然的探索机制
   
2. 策略梯度要求
   需要评估所有动作的概率
   如果总是argmax，其他动作永远不更新

3. 连续改进
   初期：P(左)=0.51, P(右)=0.49 → 都会尝试
   后期：P(左)=0.99, P(右)=0.01 → 主要选左
   
为什么DQN用ε-greedy而不是直接sample？

DQN学习的是Q值，不是概率
如果要sample，需要把Q值转成概率：
prob = softmax(Q)  # 或 Boltzmann分布

但这不是DQN的设计思想
DQN用确定性策略 + ε-greedy探索

代码体现：
REINFORCE第136行：
a = Categorical(prob).sample()  # 随机采样

DQN（如果有）：
a = q(s).argmax()  # 确定性选择


【问题9】为什么Policy网络的学习率(0.0002)比DQN(0.0005)更小？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
因为policy gradient方差更大，需要更小心

REINFORCE的梯度：
∇L = ∇log π(a|s) × G_t
     ↑              ↑
   概率的梯度     回报（方差大）

问题：G_t方差大
CartPole: G_t可能在10-500范围
→ 梯度 = ∇log π × G_t 波动很大

DQN的梯度：
∇L = ∇Q(s,a) × (Q(s,a) - target)
     ↑            ↑
   Q值梯度     TD error（方差小）

TD error = Q(s,a) - [r + γmax Q(s',a')]
通常在±5范围内
→ 梯度相对稳定

学习率的影响：
如果REINFORCE用大学习率(0.0005)：
- 某个episode G_t=500 → 梯度很大
- 参数更新太多
- 下个episode可能完全不同
- 策略震荡，不收敛

用小学习率(0.0002)：
- 缓慢更新
- 给方差时间平均
- 更稳定

类比：
DQN像开高速公路（平稳）→ 可以开快点
REINFORCE像山路（颠簸）→ 要开慢点

实验对比（CartPole）：
learning_rate = 0.0005:
→ REINFORCE可能发散或震荡

learning_rate = 0.0002:
→ 稳定收敛

learning_rate = 0.0001:
→ 太慢，3000 episodes不够

代码：
第10行：learning_rate = 0.0002


【问题10】为什么要累积梯度，而不是每步更新？(第111行)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
REINFORCE必须等整个episode结束

原因1：需要完整的回报G_t
G_t = r_t + γr_{t+1} + ... + γ^T r_T
→ 必须知道所有未来奖励
→ 只有episode结束才知道

如果每步更新：
第1步：G_1 = r_1 + γ×???  # 不知道未来
→ 无法计算！

原因2：策略梯度的数学要求
∇J(θ) = E_{τ~π}[Σ_t ∇log π(a_t|s_t) × G_t]
        ↑
      期望是对完整轨迹τ

一个episode就是一个完整轨迹
必须完整采样才能估计期望

原因3：累积梯度的效率
PyTorch的backward()会累积梯度
→ 多次backward()，梯度相加
→ 最后一次step()统一更新

代码流程：
第97行：self.optimizer.zero_grad()  # 清空
第100-111行：for循环
  第111行：loss.backward()  # 累积梯度，不更新
第113行：self.optimizer.step()  # 一次性更新

如果每步都step()：
for r, prob in self.data[::-1]:
    R = r + gamma * R
    loss = -torch.log(prob) * R
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()  # 每步都更新
    
问题：
- 每步更新的方向可能相反
- 没有整体优化
- 效率低

正确做法（代码中的）：
- 累积整个episode的梯度
- 一次性更新
- 整体优化方向


【问题11】REINFORCE能用Experience Replay吗？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
理论上不能直接用，但有变体可以

标准REINFORCE不能用的原因：

1. On-policy要求
   梯度公式要求数据来自当前策略π_θ
   buffer里的旧数据来自π_{θ_old}
   → 梯度估计有偏

2. 完整episode要求
   需要完整的G_t = Σ γ^k r_{t+k}
   buffer里存的是单步转移(s,a,r,s')
   不是完整episode

如果强行用buffer：
1. 存完整episode
   buffer = [episode1, episode2, ...]
   
   问题：
   - 旧episode的策略已经变了
   - 梯度有偏

2. 重要性采样（Importance Sampling）
   修正策略差异：
   ∇J = E_{τ~π_old}[ρ × ∇log π_θ × G_t]
   其中 ρ = π_θ(a|s) / π_old(a|s)
   
   问题：
   - ρ方差很大
   - episode长时，ρ = Π ρ_t → 指数爆炸

可行的变体：

1. PPO (Proximal Policy Optimization)
   限制策略变化：
   clip(ρ, 1-ε, 1+ε)
   → 可以用多个epochs
   → 类似"温和的"replay

2. ACER (Actor-Critic with Experience Replay)
   - 用Q函数估计，而不是Monte Carlo
   - 加importance sampling
   - 专门设计支持replay

标准REINFORCE：
- 不用replay buffer
- 每episode数据用一次
- 简单但效率低

代码体现：
第28行：self.data = []  # 临时存储，不是长期buffer
第119行：self.data = []  # 用完就清空


【问题12】如何理解log概率在梯度中的作用？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
log trick的数学推导

策略梯度目标：
J(θ) = E_{τ~π_θ}[R(τ)]

求梯度：
∇J(θ) = ∇E_{τ~π_θ}[R(τ)]
      = ∇∫ p(τ|θ) R(τ) dτ

log trick：
∇p(τ|θ) = p(τ|θ) × ∇log p(τ|θ)
因为 ∇log p = ∇p / p

代入：
∇J = ∫ p(τ|θ) × ∇log p(τ|θ) × R(τ) dτ
   = E_{τ~π_θ}[∇log p(τ|θ) × R(τ)]

展开轨迹概率：
log p(τ|θ) = log[p(s_0)Π π_θ(a_t|s_t)p(s_{t+1}|s_t,a_t)]
           = log p(s_0) + Σ log π_θ(a_t|s_t) + Σ log p(s_{t+1}|s_t,a_t)

求梯度（只有π_θ含θ）：
∇log p(τ|θ) = Σ ∇log π_θ(a_t|s_t)

最终：
∇J = E[Σ ∇log π_θ(a_t|s_t) × G_t]

为什么需要log？

不用log的话：
∇π(a|s) 是概率的梯度，范围[-1,1]

用log后：
∇log π(a|s) = ∇π(a|s) / π(a|s)
→ 自动归一化
→ 大概率动作梯度小（稳定）
→ 小概率动作梯度大（鼓励探索）

具体例子：
π(a|s) = 0.9:
  ∇log π = ∇π / 0.9  # 梯度被除以0.9

π(a|s) = 0.1:
  ∇log π = ∇π / 0.1  # 梯度被除以0.1（放大10倍）

效果：
- 高概率动作：小心调整
- 低概率动作：大胆尝试

代码：
第109行：loss = -torch.log(prob) * R
         torch.log(prob) 计算 log π(a|s)


【问题13】REINFORCE的优缺点是什么？适用场景？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：

优点：

1. 简单直观
   - 代码只有80行
   - 概念清晰：直接优化策略
   - 易于理解和实现

2. 可以处理连续动作
   - DQN: 离散动作（argmax）
   - REINFORCE: 连续动作（采样高斯分布）
   
   例如：机器人控制
   动作 = [关节1角度, 关节2角度, ...]
   → 可以从高斯分布N(μ,σ)采样

3. 直接优化期望回报
   - 不需要价值函数
   - 目标明确

4. 随机策略
   - 天然支持探索
   - 某些任务需要随机性（如石头剪刀布）

缺点：

1. 方差大
   - Monte Carlo估计
   - 需要很多样本
   - 训练不稳定

2. 样本效率低
   - On-policy
   - 数据只用一次
   - 需要更多episodes

3. 学习慢
   - 每episode只更新一次
   - 收敛慢

4. 对超参数敏感
   - 学习率要小心设置
   - 容易发散

适用场景：

✓ 连续动作空间（机器人控制）
✓ 需要随机策略（部分观察环境）
✓ 作为基准算法（研究用）
✓ 简单环境（快速原型）

不适用：

✗ 需要快速收敛（用DQN或A3C）
✗ 采样代价高（真实机器人）
✗ 离散动作且确定性策略够用（用DQN）

实际应用：
通常不单独用REINFORCE，而是：
- 加baseline → Actor-Critic
- 加优势函数 → A2C/A3C
- 加信任域 → TRPO/PPO


【问题14】self.data的结构是什么？为什么这样设计？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
self.data的结构

定义：
self.data = []  # 列表

存储内容：
[(r1, prob1), (r2, prob2), ..., (rT, probT)]

每个元素：
(r, prob) 其中：
  r: float - 当前步的即时奖励
  prob: tensor - 执行动作的概率 π(a|s)

具体例子：
episode有3步：
step1: s1 → a=左(P=0.7) → r=1.0
step2: s2 → a=右(P=0.3) → r=1.0  
step3: s3 → a=左(P=0.8) → r=1.0

self.data = [
    (1.0, tensor(0.7)),
    (1.0, tensor(0.3)),
    (1.0, tensor(0.8))
]

为什么这样设计？

1. 只存必要信息
   REINFORCE需要：
   - 奖励r → 计算G_t
   - 概率π(a|s) → 计算∇log π
   
   不需要：
   - 状态s（前向传播时已用）
   - 动作a（已经选了）
   - 下一状态s'（不用）

2. 节省内存
   只存2个值，不是完整transition (s,a,r,s')
   
3. 方便计算
   for r, prob in self.data[::-1]:
       R = r + gamma * R  # 用r
       loss = -torch.log(prob) * R  # 用prob

为什么存prob而不存a？

需要的是π(a|s)，不是a本身

如果存a：
self.data = [(r, a), ...]

训练时：
for r, a in self.data:
    prob = forward(s)  ← 但s已经没了！
    loss = -torch.log(prob[a]) * R

问题：没存s，无法重新计算prob

解决：存prob
prob已经是π(a|s)的值
不需要重新计算

代码体现：
第28行：def put_data(self, item)
        self.data.append(item)

第141行：pi.put_data((r, prob[a]))
         存储(奖励, 动作概率)

第100行：for r, prob in self.data[::-1]:
         使用存储的数据


【问题15】与DQN代码对比，REINFORCE简化了什么？缺少了什么？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：

简化的部分：

1. 没有Replay Buffer
   DQN: 50000容量的buffer
   REINFORCE: 只有临时的self.data
   
   代码行数：
   DQN: 17-41行（25行）
   REINFORCE: 无

2. 没有Target Network
   DQN: q 和 q_target 两个网络
   REINFORCE: 只有一个Policy网络
   
   代码：
   DQN需要同步：q_target.load_state_dict(q.state_dict())
   REINFORCE不需要

3. 训练逻辑更简单
   DQN的train函数：
   - 采样batch
   - 计算Q值
   - 计算target
   - 计算loss
   - 10次循环
   
   REINFORCE的train_net:
   - 计算G_t
   - 计算loss
   - 一次更新

4. 不需要ε-greedy
   REINFORCE自带随机性（采样）
   DQN需要显式探索（epsilon）

代码对比：
┌────────────────┬─────────┬──────────────┐
│                │ DQN     │ REINFORCE    │
├────────────────┼─────────┼──────────────┤
│ 总行数         │ 136     │ 81           │
│ ReplayBuffer   │ 25行    │ 2行(data)    │
│ 网络数量       │ 2       │ 1            │
│ train函数      │ 14行    │ 10行         │
│ 超参数         │ 4个     │ 2个          │
└────────────────┴─────────┴──────────────┘

缺少的关键功能：

1. 经验回放
   → 数据效率低

2. Target network
   → 不需要（没有bootstrap）

3. Mini-batch训练
   → 每episode整体更新

4. Baseline/Critic
   → 方差大
   → 改进版：Actor-Critic会加上

优劣对比：
REINFORCE:
  ✓ 代码简单
  ✓ 概念清晰
  ✗ 效率低
  ✗ 方差大

DQN:
  ✓ 数据效率高
  ✓ 收敛快
  ✗ 代码复杂
  ✗ 只能离散动作

总结：
REINFORCE是policy gradient的最简形式
适合教学，但实际应用要改进
→ 加baseline → Actor-Critic
→ 加多个worker → A3C
→ 加trust region → PPO

"""
