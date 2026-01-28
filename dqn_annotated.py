"""
DQN (Deep Q-Network) 算法实现 - CartPole环境
===================================================

算法核心概念：
1. Q-learning: 学习状态-动作价值函数 Q(s,a)
2. 深度神经网络: 用神经网络逼近Q函数
3. Experience Replay: 打破数据相关性，提高样本效率
4. Target Network: 稳定训练过程

作者：minimalRL
环境：CartPole-v1 (平衡杆子游戏)
"""

import gymnasium as gym      # OpenAI Gym - 强化学习环境库
import collections           # 用于实现双端队列deque（Replay Buffer）
import random               # 用于随机采样和探索

import torch                # PyTorch深度学习框架
import torch.nn as nn       # 神经网络模块
import torch.nn.functional as F  # 激活函数、损失函数
import torch.optim as optim # 优化器（Adam等）
import matplotlib.pyplot as plt  # 绘图库

# ============================================================================
# 超参数设置 (Hyperparameters)
# ============================================================================
learning_rate = 0.0005   # 学习率α: 控制每次参数更新的步长
                         # 0.0005是较小的值，保证训练稳定
                         
gamma = 0.98             # 折扣因子γ: 控制对未来奖励的重视程度
                         # 0.98意味着非常重视未来(98%权重)
                         # 公式: target = r + γ × max Q(s',a')
                         
buffer_limit = 50000     # Experience Replay Buffer的最大容量
                         # 存储最近50000条经验(s, a, r, s', done)
                         # 旧数据会被自动删除
                         
batch_size = 32          # Mini-batch大小: 每次训练采样32条数据
                         # 32是经验值，平衡了训练速度和稳定性

# ============================================================================
# Experience Replay Buffer (经验回放缓冲区)
# ============================================================================
class ReplayBuffer():
    """
    经验回放缓冲区 - DQN的核心组件之一
    
    作用：
    1. 存储历史经验 (s, a, r, s', done)
    2. 随机采样mini-batch用于训练
    3. 打破数据的时间相关性
    
    优势：
    - 提高数据利用效率（每条数据可多次使用）
    - 降低样本方差（随机采样）
    - 支持off-policy学习
    """
    
    def __init__(self):
        """初始化Buffer"""
        # deque = 双端队列，支持高效的添加和删除
        # maxlen=50000: 自动保持最多50000条，满了会删除最老的
        self.buffer = collections.deque(maxlen=buffer_limit)
    
    def put(self, transition):
        """
        存储一条经验到buffer
        
        参数:
            transition: (s, a, r, s', done_mask) 元组
                s: 当前状态
                a: 执行的动作
                r: 获得的奖励
                s': 下一个状态
                done_mask: 是否终止 (1.0=继续, 0.0=结束)
        """
        self.buffer.append(transition)
    
    def sample(self, n):
        """
        从buffer中随机采样n条经验
        
        参数:
            n: 采样数量 (通常是batch_size=32)
        
        返回:
            5个PyTorch tensor:
            - s: 状态 [batch_size, 4]
            - a: 动作 [batch_size, 1]
            - r: 奖励 [batch_size, 1]
            - s_prime: 下一状态 [batch_size, 4]
            - done_mask: 终止标记 [batch_size, 1]
        """
        # 从buffer中随机抽取n条经验
        mini_batch = random.sample(self.buffer, n)
        
        # 创建5个空列表，用于分别存储s, a, r, s', done
        s_lst, a_lst, r_lst, s_prime_lst, done_mask_lst = [], [], [], [], []
        
        # 遍历每条经验，拆分并存入对应的列表
        for transition in mini_batch:
            s, a, r, s_prime, done_mask = transition
            s_lst.append(s)
            a_lst.append([a])           # 包装成[a]以便变成2D tensor
            r_lst.append([r])           # 同上
            s_prime_lst.append(s_prime)
            done_mask_lst.append([done_mask])  # 同上

        # 将Python列表转换为PyTorch tensor，方便神经网络处理
        return torch.tensor(s_lst, dtype=torch.float), \
               torch.tensor(a_lst), \
               torch.tensor(r_lst), \
               torch.tensor(s_prime_lst, dtype=torch.float), \
               torch.tensor(done_mask_lst)
    
    def size(self):
        """返回buffer中当前存储的经验数量"""
        return len(self.buffer)

# ============================================================================
# Q-Network (Q网络)
# ============================================================================
class Qnet(nn.Module):
    """
    Q网络 - 用神经网络逼近Q函数
    
    网络结构:
        输入层: 4维 (CartPole的状态: 位置, 速度, 角度, 角速度)
        隐藏层1: 128个神经元 + ReLU激活
        隐藏层2: 128个神经元 + ReLU激活
        输出层: 2维 (两个动作的Q值: 左推, 右推)
    
    功能:
        Q(s, a) = 在状态s执行动作a的预期累积奖励
    """
    
    def __init__(self):
        """初始化网络层"""
        super(Qnet, self).__init__()
        self.fc1 = nn.Linear(4, 128)    # 全连接层1: 4 → 128
        self.fc2 = nn.Linear(128, 128)  # 全连接层2: 128 → 128
        self.fc3 = nn.Linear(128, 2)    # 输出层: 128 → 2

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 状态tensor [batch_size, 4]
        
        返回:
            Q值 [batch_size, 2] - 每个动作的Q值
        """
        x = F.relu(self.fc1(x))  # 第一层 + ReLU激活
        x = F.relu(self.fc2(x))  # 第二层 + ReLU激活
        x = self.fc3(x)          # 输出层（不需要激活）
        return x
      
    def sample_action(self, obs, epsilon):
        """
        ε-greedy策略: 选择动作
        
        参数:
            obs: 当前状态
            epsilon: 探索概率 (0到1之间)
        
        返回:
            动作: 0(左推) 或 1(右推)
        
        策略:
            - epsilon概率: 随机选择 (探索)
            - (1-epsilon)概率: 选择Q值最大的动作 (利用)
        """
        out = self.forward(obs)  # 计算Q值 [Q(s,左), Q(s,右)]
        coin = random.random()   # 生成[0,1)随机数
        
        if coin < epsilon: 
            # 探索：随机选择动作
            return random.randint(0, 1)
        else: 
            # 利用：选择Q值最大的动作
            return out.argmax().item()
            
# ============================================================================
# 训练函数
# ============================================================================
def train(q, q_target, memory, optimizer):
    """
    DQN训练函数 - 核心算法实现
    
    参数:
        q: 主Q网络 (不断更新的网络)
        q_target: 目标Q网络 (定期同步，用于计算稳定的target)
        memory: Experience Replay Buffer
        optimizer: 优化器 (Adam)
    
    算法步骤:
        1. 从buffer随机采样mini-batch
        2. 计算当前Q值: Q(s,a)
        3. 计算目标Q值: y = r + γ × max Q_target(s',a')
        4. 最小化loss: (Q(s,a) - y)²
        5. 反向传播更新主网络参数
    """
    
    # 训练10次 (相当于理论中的S=10次梯度下降)
    for i in range(10):
        # 步骤1: 从buffer随机采样32条经验
        s, a, r, s_prime, done_mask = memory.sample(batch_size)

        # 步骤2: 计算当前Q值 Q(s,a)
        q_out = q(s)              # 所有动作的Q值 [batch_size, 2]
        q_a = q_out.gather(1, a)  # 选择实际执行的动作a的Q值 [batch_size, 1]
        
        # 步骤3: 计算目标Q值 y = r + γ × max Q_target(s',a')
        # 关键: 使用target网络计算，保证目标相对稳定
        max_q_prime = q_target(s_prime).max(1)[0].unsqueeze(1)  # max Q(s',a')
        target = r + gamma * max_q_prime * done_mask
        # done_mask: 如果episode结束，未来价值为0
        
        # 步骤4: 计算损失 - Smooth L1 Loss (比MSE更鲁棒)
        loss = F.smooth_l1_loss(q_a, target)
        
        # 步骤5: 反向传播 + 参数更新
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数

# ============================================================================
# 主函数
# ============================================================================
def main():
    """
    主训练循环
    
    流程:
        1. 初始化环境和网络
        2. 2000个episodes训练
        3. 每个episode:
           - 用ε-greedy策略收集数据
           - 存入replay buffer
           - 从buffer采样训练
        4. 每20个episodes同步target网络
        5. 绘制学习曲线
    """
    
    # ========== 初始化 ==========
    env = gym.make('CartPole-v1')  # 创建CartPole环境
    
    # 创建主Q网络 (不断更新)
    q = Qnet()
    
    # 创建目标Q网络 (定期同步)
    q_target = Qnet()
    q_target.load_state_dict(q.state_dict())  # 初始化为相同参数
    
    # 创建Replay Buffer
    memory = ReplayBuffer()

    # 训练相关变量
    print_interval = 20   # 每20个episode打印一次
    score = 0.0           # 累积得分
    optimizer = optim.Adam(q.parameters(), lr=learning_rate)  # Adam优化器
    
    # 记录学习曲线数据
    episode_list = []  # episode编号
    score_list = []    # 平均得分

    # ========== 训练循环 ==========
    for n_epi in range(2000):
        # epsilon衰减: 从8%线性降到1%
        # 随着训练进行，减少探索，增加利用
        epsilon = max(0.01, 0.08 - 0.01*(n_epi/200))
        
        # 重置环境，开始新episode
        s, _ = env.reset()
        done = False

        # ========== Episode循环 ==========
        while not done:
            # 1. 选择动作 (ε-greedy策略)
            a = q.sample_action(torch.from_numpy(s).float(), epsilon)
            
            # 2. 执行动作，观察结果
            s_prime, r, done, truncated, info = env.step(a)
            done = done or truncated  # CartPole达到500步也算完成
            
            # 3. 计算done_mask (如果结束，未来价值为0)
            done_mask = 0.0 if done else 1.0
            
            # 4. 存储经验到replay buffer
            # 注意：奖励除以100做归一化，稳定训练
            memory.put((s, a, r/100.0, s_prime, done_mask))
            
            # 5. 移动到下一状态
            s = s_prime

            # 6. 累积得分
            score += r
            if done:
                break
        
        # ========== 训练Q网络 ==========
        # 只有buffer中有足够数据时才开始训练
        if memory.size() > 2000:
            train(q, q_target, memory, optimizer)

        # ========== 定期更新target网络和打印进度 ==========
        if n_epi % print_interval == 0 and n_epi != 0:
            # 同步target网络参数 (这是DQN的关键技巧)
            q_target.load_state_dict(q.state_dict())
            
            # 计算并打印平均得分
            avg_score = score / print_interval
            print("n_episode :{}, score : {:.1f}, n_buffer : {}, eps : {:.1f}%".format(
                n_epi, avg_score, memory.size(), epsilon*100))
            
            # 记录学习曲线数据
            episode_list.append(n_epi)
            score_list.append(avg_score)
            score = 0.0
    
    env.close()
    
    # ========== 绘制学习曲线 ==========
    plt.figure(figsize=(10, 6))
    plt.plot(episode_list, score_list, 'b-', linewidth=2)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Average Score', fontsize=12)
    plt.title('DQN Learning Curve (CartPole-v1)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig('dqn_learning_curve.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n学习曲线已保存到 dqn_learning_curve.png")

# ============================================================================
# 程序入口
# ============================================================================
if __name__ == '__main__':
    main()

"""
================================================================================
老师可能的提问及答案 (Meeting Q&A Preparation)
================================================================================

【问题1】为什么需要Experience Replay Buffer？不用会怎样？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
不用Experience Replay的问题：
1. 数据高度相关：连续的经验(s1,a1,r1,s1'), (s2,a2,r2,s2')时间相关性强
   → 神经网络容易过拟合到局部序列
   → 学习不稳定

2. 数据效率低：每条经验只用一次就丢弃
   → 浪费宝贵的交互数据
   → 需要更多episodes才能收敛

3. 违反IID假设：神经网络训练假设数据独立同分布
   → 连续数据违反此假设
   → 梯度估计方差大

使用Experience Replay的好处：
1. ✓ 打破时间相关性（随机采样）
2. ✓ 提高数据效率（重复使用）
3. ✓ 降低方差（mini-batch平均）

代码体现：
- 第78行：存储经验 memory.put()
- 第209行：随机采样 memory.sample(32)


【问题2】为什么需要两个网络（q和q_target）？只用一个不行吗？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
只用一个网络的问题（Moving Target Problem）：
target = r + γ × max Q_φ(s',a')
                    ↑
                每次更新φ，target也在变！

具体例子：
第1次：Q_φ(s',a') = 3.0 → target = 1 + 0.98×3.0 = 3.94
更新φ后
第2次：Q_φ(s',a') = 3.5 → target = 1 + 0.98×3.5 = 4.43
                            ↑ 目标在移动！

就像射箭时靶子在移动，很难命中 → 训练不稳定、可能发散

使用Target Network的好处：
target = r + γ × max Q_φ_target(s',a')
                     ↑
                固定一段时间（20 episodes）

→ 目标相对稳定
→ 训练收敛更可靠

代码体现：
- 第251-255行：创建两个网络
- 第217行：用target网络计算目标
- 第311行：每20 episodes同步一次


【问题3】为什么epsilon要衰减？一直用0.1不行吗？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
探索vs利用的权衡（Exploration-Exploitation Tradeoff）

训练初期（epsilon=0.08）：
- Q网络还不准，需要多探索
- 随机选择帮助发现好策略
- 避免过早收敛到次优解

训练后期（epsilon=0.01）：
- Q网络已经较准，应多利用
- 减少随机，稳定提升性能
- 但保留1%探索防止局部最优

如果一直 epsilon=0.1：
- 后期仍有10%随机选择
- 性能无法达到最优
- 得分会有较大波动

如果一直 epsilon=0：
- 完全不探索
- 可能困在局部最优
- 无法发现更好策略

代码体现：
第273行：epsilon = max(0.01, 0.08 - 0.01*(n_epi/200))
从8%线性衰减到1%


【问题4】为什么奖励要除以100？(第293行)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
奖励归一化（Reward Normalization）

原始奖励：每步 r = 1.0
累积奖励：一个episode可达 100-500

问题：
- 数值太大，梯度可能爆炸
- 难以与神经网络输出（通常[-1,1]范围）匹配

除以100后：每步 r = 0.01
→ 累积奖励范围：1-5
→ 数值更小，训练更稳定
→ 收敛更快

类似的技巧：
- 状态归一化
- 梯度裁剪
- Batch Normalization

代码：
第293行：memory.put((s, a, r/100.0, s_prime, done_mask))


【问题5】为什么训练10次？(train函数中的for i in range(10))
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
对应理论中的S步梯度下降

理论：Fitted Q-Iteration
- K次大循环：重新计算targets
- S次小循环：用同一batch targets训练

这里的"10次"就是S=10

作用：
1. 充分利用采样的数据
   采样32条数据，用10次而不是1次
   → 提高数据效率

2. 让Q网络充分学习当前batch
   → 更好地拟合targets

如果只训练1次：
- 学习不充分
- 数据利用率低
- 需要更多episodes

如果训练太多次（如100次）：
- 过拟合当前batch
- 训练时间长
- 性能不一定更好

10是经验值，平衡了效率和效果

代码体现：
第207行：for i in range(10)


【问题6】done_mask的作用是什么？为什么要这样设计？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
处理终止状态（Terminal State）

Bellman方程：
Q(s,a) = r + γ × max Q(s',a')

但如果s'是终止状态（episode结束）：
→ 没有未来了！
→ Q(s',a') 应该是0

done_mask的设计：
done_mask = 0.0 if done else 1.0

target = r + γ × max Q(s',a') × done_mask
                                ↑
如果done=True:  target = r + γ × Q × 0 = r
如果done=False: target = r + γ × Q × 1 = r + γQ (正常)

例子：
CartPole杆子倒了：
- done=True
- done_mask=0.0
- target = r (只有当前奖励，没有未来)

杆子还直立：
- done=False
- done_mask=1.0
- target = r + γ × max Q(s',a') (有未来价值)

代码体现：
第289行：done_mask = 0.0 if done else 1.0
第218行：target = r + gamma * max_q_prime * done_mask


【问题7】这个算法是on-policy还是off-policy？为什么？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
Off-policy算法

理由：
1. 更新不依赖收集数据的策略
   target = r + γ × max Q(s',a')
                  ↑
            总是选最优（贪心），不管数据怎么收集的

2. 可以使用任意策略收集数据
   实际用的是ε-greedy（epsilon=0.08→0.01）
   但更新时总是用max（最优策略）
   → 收集策略 ≠ 学习策略

3. 支持Experience Replay
   buffer里的数据来自不同时期的策略
   都能用于训练
   → 这是off-policy才能做到的

对比on-policy（如REINFORCE）：
- 必须用当前策略π收集数据
- 策略更新后，旧数据废弃
- 不能用Experience Replay

代码体现：
第282行：用ε-greedy收集（探索+利用）
第217行：用max更新（纯贪心）
→ 两者不同 → off-policy


【问题8】如果buffer_limit设置太小会怎样？太大呢？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
buffer_limit = 50000 是个权衡

太小（如1000）的问题：
1. 数据多样性不足
   → 只有最近1000条经验
   → 缺乏早期探索的经验
   → 可能遗忘重要经验

2. 容易过拟合
   → 反复在相似数据上训练
   → 泛化能力差

3. 打破相关性能力弱
   → 1000条可能来自相近时期
   → 仍有一定相关性

太大（如1000000）的问题：
1. 内存占用大
   100万条 × 每条约40字节 ≈ 40MB
   对于简单问题浪费内存

2. 包含过时数据
   → 早期策略很差时收集的数据
   → 可能误导当前学习
   → 降低训练效率

3. 采样效率低
   → 好数据被稀释
   → 需要更多采样才能抽到关键经验

50000的选择：
- CartPole平均100-200步/episode
- 50000条 ≈ 250-500 episodes的数据
- 足够多样性
- 内存可接受（~2MB）
- 平衡新旧数据

不同环境需要不同大小：
- 简单环境（CartPole）：10000-50000
- 复杂环境（Atari）：100000-1000000


【问题9】为什么用Smooth L1 Loss而不是MSE？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
Smooth L1 Loss = Huber Loss 的变体

定义：
           { 0.5 × x²              if |x| < 1
L(x) =    {
           { |x| - 0.5             otherwise

对比MSE：
L_MSE(x) = x²

区别：
MSE: 误差大时，梯度 = 2x（线性增长）
     误差=10 → 梯度=20
     误差=100 → 梯度=200

Smooth L1: 误差大时，梯度 = ±1（常数）
          误差=10 → 梯度=1
          误差=100 → 梯度=1

优势：
1. 对异常值（outlier）更鲁棒
   偶尔的大误差不会产生巨大梯度
   → 训练更稳定

2. 避免梯度爆炸
   Q值估计初期可能很不准
   → 误差很大
   → MSE会导致梯度爆炸
   → Smooth L1限制了梯度大小

3. 收敛更稳定
   在RL中，target不是固定的
   Smooth L1的鲁棒性很重要

例子：
某条数据：Q(s,a) = 2.0, target = 15.0
误差 = 13.0

MSE:        loss = 13² = 169,  梯度 = 26
Smooth L1:  loss = 13-0.5 = 12.5,  梯度 = 1

代码体现：
第222行：loss = F.smooth_l1_loss(q_a, target)


【问题10】batch_size=32，为什么选32？更大或更小会怎样？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
batch_size是训练稳定性和速度的权衡

太小（如4）：
1. 梯度估计方差大
   只用4条数据算梯度
   → 方向不准确
   → 训练不稳定

2. 更新频繁但噪声大
   → 可能震荡
   → 收敛慢

3. GPU利用率低
   → 浪费计算资源

太大（如256）：
1. 需要更大的buffer
   要等buffer有足够数据才能采样

2. 梯度更新慢
   每次更新计算量大
   → 训练慢

3. 可能错过重要更新
   → 灵活性差

32的优势：
1. 平衡方差和效率
   32条取平均 → 梯度相对稳定
   计算量适中 → 更新频率合理

2. GPU友好
   32是2的幂次，GPU优化好

3. 经验值
   深度学习中32是常用值
   效果经过验证

实践建议：
- 简单问题：32-64
- 复杂问题：64-128
- 资源充足：可以更大

代码体现：
第39行：batch_size = 32
第209行：memory.sample(batch_size)


【问题11】为什么每20个episodes才同步target network？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
同步频率是稳定性和时效性的权衡

太频繁（如每episode）：
- target网络更新太快
- 相当于没有target network
- 又回到moving target问题
- 失去稳定训练的效果

太慢（如每1000 episodes）：
- target网络过时
- 计算的目标值不准确
- 学习到过时的策略
- 收敛速度慢

20 episodes的原因：
1. 让target保持一段时间稳定
   20个episodes内，target不变
   → 有效避免moving target

2. 不至于太过时
   CartPole一个episode约100-200步
   20个episodes ≈ 2000-4000步
   → target还算新鲜

3. 经验值
   对于简单环境，20是好的选择

不同环境建议：
- 快速环境（CartPole）：10-20 episodes
- 慢速环境（Atari）：1000-10000 steps
- 或者用软更新：τ=0.005
  q_target = τ×q + (1-τ)×q_target

代码体现：
第261行：print_interval = 20
第309-311行：每20 episodes同步


【问题12】如果去掉Experience Replay但保留Target Network会怎样？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
两个技巧各有独立作用，去掉任一个都有问题

只用Target Network（无Experience Replay）：
代码变化：
  每步直接用当前数据训练，不存buffer
  for step in range(max_steps):
      s,a,r,s' = play_one_step()
      target = r + γ × max Q_target(s',a')
      loss = (Q(s,a) - target)²
      update()

问题：
1. ✓ 目标稳定（有target network）
2. ✗ 数据强相关（连续的s→s'→s''）
   → 过拟合到局部轨迹
   → 学习不稳定
3. ✗ 数据效率低（每条只用一次）
   → 需要更多交互

结果：
可能学会，但需要更多episodes
训练曲线会很抖动

实际效果：
CartPole从2000 episodes可能需要5000+


只用Experience Replay（无Target Network）：
代码变化：
  用同一个网络计算target
  target = r + γ × max Q(s',a')  # 用q，不是q_target

问题：
1. ✓ 数据解相关（随机采样）
2. ✗ 目标移动（moving target）
   → 每次更新q，target也变
   → 训练可能发散

结果：
CartPole仍可能学会（问题简单）
但复杂问题（Atari）会发散

结论：
两个技巧协同工作，缺一不可！
- Experience Replay: 解决数据相关性
- Target Network: 解决目标移动

代码体现：
第78行+第209行：Experience Replay
第251-255行+第311行：Target Network


【问题13】CartPole这个环境为什么适合用来测试DQN？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
CartPole是经典的RL测试环境

适合的原因：

1. 状态空间小（4维）
   [位置, 速度, 角度, 角速度]
   → 简单神经网络就够
   → 训练快，适合学习和调试

2. 动作空间离散且小（2个）
   [左推, 右推]
   → Q网络输出2维即可
   → 比连续动作简单

3. 奖励稀疏但清晰
   每步 +1（杆子直立）
   → 明确的优化目标

4. 训练快
   几千个episodes即可学会
   → 几分钟就能看到结果
   → 适合快速验证算法

5. 有明确的成功标准
   平均得分 > 195（连续100 episodes）
   → 容易判断是否学会

6. 容易可视化
   可以渲染看杆子平衡
   → 直观理解策略

缺点：
- 太简单，不能完全体现DQN优势
- 表格Q-learning也能解决
- 不需要深度网络

DQN真正的威力：
Atari游戏（像素图像作为输入）
→ 需要卷积网络提取特征
→ 这才是DQN的突破

但CarTPole仍是：
✓ 学习RL的好起点
✓ 测试算法的快速工具
✓ 调试代码的理想环境


【问题14】如果换成更复杂的环境（如Atari），代码需要改什么？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
主要改动3个地方

1. 网络结构（Qnet类）
━━━━━━━━━━━━━━━━━━━━
CartPole: 全连接网络
  输入4维 → FC → FC → 输出2维

Atari: 卷积网络（CNN）
  输入: 84×84×4 图像
  
  class Qnet(nn.Module):
      def __init__(self):
          super().__init__()
          # 卷积层提取特征
          self.conv1 = nn.Conv2d(4, 32, 8, stride=4)
          self.conv2 = nn.Conv2d(32, 64, 4, stride=2)
          self.conv3 = nn.Conv2d(64, 64, 3, stride=1)
          # 全连接层
          self.fc1 = nn.Linear(7*7*64, 512)
          self.fc2 = nn.Linear(512, num_actions)
      
      def forward(self, x):
          x = F.relu(self.conv1(x))
          x = F.relu(self.conv2(x))
          x = F.relu(self.conv3(x))
          x = x.view(x.size(0), -1)
          x = F.relu(self.fc1(x))
          return self.fc2(x)

2. 超参数调整
━━━━━━━━━━━━━━━━━━━━━
CartPole:
  buffer_limit = 50000
  batch_size = 32
  learning_rate = 0.0005
  gamma = 0.98
  episodes = 2000

Atari:
  buffer_limit = 1000000  # 100万（需要更多经验）
  batch_size = 32         # 保持
  learning_rate = 0.00025 # 更小（更复杂，需谨慎）
  gamma = 0.99            # 更重视未来
  training_steps = 10000000  # 1000万步（不是episodes）

3. 状态预处理
━━━━━━━━━━━━━━━━━━━━━
CartPole: 直接使用状态
  s = env.reset()
  
Atari: 需要预处理图像
  def preprocess(frame):
      # 灰度化
      gray = rgb2gray(frame)
      # 缩放到84×84
      resized = resize(gray, (84, 84))
      # 归一化到[0,1]
      return resized / 255.0
  
  # 堆叠4帧（捕捉运动）
  def stack_frames(frames):
      return np.stack(frames, axis=0)

4. 其他改动
━━━━━━━━━━━━━━━━━━━━━
- 帧跳过（Frame Skip）：每4帧执行一次动作
- 生命数处理：游戏结束 vs 丢一条命
- 奖励裁剪：r = np.clip(r, -1, 1)
- 更频繁的target network更新：每10000步

总结：
核心算法不变（DQN逻辑相同）
改变的是：网络结构 + 预处理 + 超参数


【问题15】这个implementation和原始DQN论文有什么区别？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
这是简化版DQN，保留核心思想，简化了细节

相同之处（核心算法）：
✓ Q-learning + 神经网络
✓ Experience Replay Buffer
✓ Target Network
✓ ε-greedy探索策略
✓ 最小化Bellman误差

简化的地方：

1. 网络结构更简单
   论文：3层卷积 + 2层全连接（用于Atari）
   这里：2层全连接（用于CartPole）

2. 没有帧堆叠
   论文：堆叠4帧捕捉运动信息
   这里：直接用单帧状态

3. 训练步数少
   论文：5000万步训练
   这里：2000个episodes（约40万步）

4. Buffer更小
   论文：100万容量
   这里：5万容量

5. 没有梯度裁剪
   论文：clip gradients to [-1, 1]
   这里：无裁剪

6. 损失函数不同
   论文：MSE
   这里：Smooth L1（更鲁棒）

7. 环境更简单
   论文：Atari游戏（49个游戏）
   这里：CartPole（玩具环境）

为什么简化？
1. 教学目的：突出核心思想
2. 快速验证：几分钟就能训练
3. 易于理解：代码简洁清晰
4. 资源要求低：普通笔记本就能跑

但核心创新完整保留：
✓ Experience Replay
✓ Target Network
→ 这两个是DQN成功的关键！

代码体现：
所有核心组件都在：
- ReplayBuffer (17-119行)
- Target Network (251-255行, 311行)
- Q-learning更新 (207-227行)

"""
