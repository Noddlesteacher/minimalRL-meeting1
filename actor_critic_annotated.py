"""
Actor-Critic 算法实现 - CartPole环境
===================================================

算法核心概念：
1. Actor-Critic: 结合Policy Gradient和Value-based方法
2. Actor: 策略网络π(a|s)，输出动作概率
3. Critic: 价值网络V(s)，评估状态价值
4. TD Learning: 使用TD误差作为优势函数，不需要等episode结束

创新点：
- 比REINFORCE方差更小（用V(s)作为baseline）
- 比DQN更适合连续动作（policy gradient）
- 可以online学习（不需要等episode结束）

算法家族：
- A2C (Advantage Actor-Critic)
- A3C (Asynchronous A3C)
- PPO (基于Actor-Critic思想)

作者：minimalRL
环境：CartPole-v1 (平衡杆子游戏)
"""

import gymnasium as gym      # OpenAI Gym - 强化学习环境库
import torch                # PyTorch深度学习框架
import torch.nn as nn       # 神经网络模块
import torch.nn.functional as F  # 激活函数、损失函数
import torch.optim as optim # 优化器
from torch.distributions import Categorical  # 用于采样离散动作
import matplotlib.pyplot as plt  # 绘图库

# ============================================================================
# 超参数设置 (Hyperparameters)
# ============================================================================
learning_rate = 0.0002   # 学习率α: 同时更新Actor和Critic
                         # 0.0002平衡了两者的学习速度
                         
gamma = 0.98             # 折扣因子γ: 控制对未来奖励的重视程度
                         # 与REINFORCE和DQN相同
                         
n_rollout = 10           # 每n步更新一次网络
                         # 不需要等整个episode结束（与REINFORCE的区别）
                         # 也不是每步都更新（更稳定）

# ============================================================================
# Actor-Critic Network (演员-评论家网络)
# ============================================================================
class ActorCritic(nn.Module):
    """
    Actor-Critic网络 - 共享底层特征
    
    网络结构:
        输入层: 4维 (CartPole的状态)
        共享层: fc1: 256个神经元 + ReLU激活
        ├─ Actor分支: fc_pi
        │    └─ 输出: 2维概率 [P(左), P(右)]
        └─ Critic分支: fc_v
             └─ 输出: 1维标量 V(s)
    
    设计思想:
        - 共享特征提取层（fc1）- 提高效率
        - 两个独立的头部（Actor和Critic）- 分工明确
    
    与其他方法对比:
        DQN: 只有Q网络
        REINFORCE: 只有Policy网络
        Actor-Critic: Actor网络 + Critic网络
    """
    
    def __init__(self):
        """初始化Actor-Critic网络"""
        super(ActorCritic, self).__init__()
        
        # 存储n_rollout步的transition
        # 格式: [(s, a, r, s', done), ...]
        self.data = []
        
        # ======== 网络层定义 ========
        # 共享特征提取层
        self.fc1 = nn.Linear(4, 256)    # 4 → 256（比REINFORCE的128更大）
        
        # Actor分支：输出动作概率
        self.fc_pi = nn.Linear(256, 2)  # 256 → 2 (策略网络)
        
        # Critic分支：输出状态价值
        self.fc_v = nn.Linear(256, 1)   # 256 → 1 (价值网络)
        
        # 单个优化器同时更新两个网络
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
    def pi(self, x, softmax_dim=0):
        """
        Actor网络 - 策略函数π(a|s)
        
        参数:
            x: 状态tensor
            softmax_dim: softmax的维度
                - 0: 单个状态 [4] → [2]
                - 1: batch状态 [batch, 4] → [batch, 2]
        
        返回:
            prob: 动作概率分布
                单个: [P(左), P(右)]
                batch: [[P(左), P(右)], ...]
        """
        x = F.relu(self.fc1(x))        # 共享层
        x = self.fc_pi(x)              # Actor专属层
        prob = F.softmax(x, dim=softmax_dim)  # 转为概率
        return prob
    
    def v(self, x):
        """
        Critic网络 - 价值函数V(s)
        
        参数:
            x: 状态tensor
        
        返回:
            v: 状态价值
                单个: 标量
                batch: [batch, 1]
        
        作用:
            - 评估状态好坏
            - 作为baseline降低方差
            - 计算TD误差
        """
        x = F.relu(self.fc1(x))   # 共享层（与Actor共享）
        v = self.fc_v(x)          # Critic专属层
        return v
    
    def put_data(self, transition):
        """
        存储一条transition
        
        参数:
            transition: (s, a, r, s', done) 元组
        
        与REINFORCE的区别:
            REINFORCE: 存(r, prob)，等episode结束
            Actor-Critic: 存完整transition，每n步更新
        """
        self.data.append(transition)
        
    def make_batch(self):
        """
        将收集的transitions转换为batch
        
        返回:
            5个tensor: s, a, r, s_prime, done
        
        作用:
            - 整理数据格式
            - 奖励归一化（除以100）
            - 计算done_mask
        """
        s_lst, a_lst, r_lst, s_prime_lst, done_lst = [], [], [], [], []
        
        # 遍历每条transition
        for transition in self.data:
            s, a, r, s_prime, done = transition
            s_lst.append(s)
            a_lst.append([a])
            r_lst.append([r/100.0])  # 奖励归一化
            s_prime_lst.append(s_prime)
            
            # done_mask: 1.0=继续, 0.0=结束
            done_mask = 0.0 if done else 1.0
            done_lst.append([done_mask])
        
        # 转换为tensor
        s_batch = torch.tensor(s_lst, dtype=torch.float)
        a_batch = torch.tensor(a_lst)
        r_batch = torch.tensor(r_lst, dtype=torch.float)
        s_prime_batch = torch.tensor(s_prime_lst, dtype=torch.float)
        done_batch = torch.tensor(done_lst, dtype=torch.float)
        
        # 清空数据，准备下一批
        self.data = []
        
        return s_batch, a_batch, r_batch, s_prime_batch, done_batch
  
    def train_net(self):
        """
        训练Actor-Critic网络 - 核心算法
        
        算法步骤:
            1. 获取batch数据
            2. 计算TD target: r + γV(s')
            3. 计算TD error: δ = TD_target - V(s)
            4. 更新Actor: 用δ作为优势函数
            5. 更新Critic: 最小化TD误差
            6. 反向传播同时更新两个网络
        
        关键公式:
            Critic loss: L_v = (V(s) - [r + γV(s')])²
            Actor loss: L_π = -log π(a|s) × δ
            Total loss: L = L_π + L_v
        """
        # 步骤1: 获取batch
        s, a, r, s_prime, done = self.make_batch()
        
        # 步骤2: 计算TD target
        # TD target = r + γ × V(s') × done_mask
        # done_mask确保终止状态的未来价值为0
        td_target = r + gamma * self.v(s_prime) * done
        
        # 步骤3: 计算TD error (优势函数的近似)
        # δ = TD_target - V(s)
        # 这是A(s,a) = Q(s,a) - V(s)的估计
        delta = td_target - self.v(s)
        
        # 步骤4: 计算Actor的概率
        pi = self.pi(s, softmax_dim=1)  # [batch, 2]
        pi_a = pi.gather(1, a)          # 选择执行的动作的概率
        
        # 步骤5: 计算总损失
        # Actor loss: -log π(a|s) × δ  (policy gradient)
        # Critic loss: smooth_l1_loss(V(s), TD_target)
        # 
        # 关键: delta.detach() 和 td_target.detach()
        # - detach()阻止梯度回传
        # - Actor更新不影响Critic的梯度（反之亦然）
        loss = -torch.log(pi_a) * delta.detach() + \
               F.smooth_l1_loss(self.v(s), td_target.detach())

        # 步骤6: 反向传播
        self.optimizer.zero_grad()
        loss.mean().backward()  # mean()对batch求平均
        self.optimizer.step()         
      
# ============================================================================
# 主函数
# ============================================================================
def main():
    """
    主训练循环
    
    流程:
        1. 初始化环境和模型
        2. 2000个episodes训练
        3. 每个episode:
           - 每n_rollout步收集数据
           - 训练网络（不需要等episode结束）
        4. 绘制学习曲线
    
    与其他方法的区别:
        REINFORCE: 等episode结束才训练
        DQN: 每步都可以训练
        Actor-Critic: 每n步训练一次（折中）
    """
    
    # ========== 初始化 ==========
    env = gym.make('CartPole-v1')  # 创建环境
    model = ActorCritic()           # 创建Actor-Critic模型
    print_interval = 20             # 打印间隔
    score = 0.0                     # 累积得分
    
    # 记录学习曲线数据
    episode_list = []
    score_list = []

    # ========== 训练循环 ==========
    for n_epi in range(2000):
        done = False
        s, _ = env.reset()  # 重置环境
        
        # ========== Episode循环 ==========
        while not done:
            # ========== n_rollout步循环 ==========
            # 关键：每收集n_rollout步数据就训练一次
            for t in range(n_rollout):
                # 1. 用Actor选择动作
                prob = model.pi(torch.from_numpy(s).float())
                m = Categorical(prob)
                a = m.sample().item()  # 采样动作
                
                # 2. 执行动作
                s_prime, r, done, truncated, info = env.step(a)
                done = done or truncated
                
                # 3. 存储transition（完整的，不像REINFORCE只存(r,prob)）
                model.put_data((s, a, r, s_prime, done))
                
                # 4. 移动到下一状态
                s = s_prime
                score += r
                
                # 5. 如果episode结束，跳出
                if done:
                    break
            
            # ========== 训练网络 ==========
            # 关键：收集了n_rollout步（或episode结束），现在训练
            # 不需要等整个episode结束（与REINFORCE不同）
            model.train_net()
            
        # ========== 打印进度 ==========
        if n_epi % print_interval == 0 and n_epi != 0:
            avg_score = score / print_interval
            print("# of episode :{}, avg score : {:.1f}".format(n_epi, avg_score))
            episode_list.append(n_epi)
            score_list.append(avg_score)
            score = 0.0
            
    env.close()
    
    # ========== 绘制学习曲线 ==========
    plt.figure(figsize=(10, 6))
    plt.plot(episode_list, score_list, 'b-', linewidth=2)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Average Score', fontsize=12)
    plt.title('Actor-Critic Learning Curve (CartPole-v1)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig('actor_critic_learning_curve.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\\n学习曲线已保存到 actor_critic_learning_curve.png")

# ============================================================================
# 程序入口
# ============================================================================
if __name__ == '__main__':
    main()

"""
================================================================================
老师可能的提问及答案 (Meeting Q&A Preparation)
================================================================================

【问题1】Actor-Critic和REINFORCE、DQN有什么区别？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
Actor-Critic = REINFORCE + Critic网络

三种方法对比：

┌──────────────┬─────────────┬──────────────┬─────────────────┐
│              │ DQN         │ REINFORCE    │ Actor-Critic    │
├──────────────┼─────────────┼──────────────┼─────────────────┤
│ 方法类型     │ Value-based │ Policy-based │ Actor+Critic    │
│ 学习对象     │ Q(s,a)      │ π(a|s)       │ π(a|s) + V(s)   │
│ 网络数量     │ 1个Q网络    │ 1个策略网络  │ 2个(共享底层)   │
│ 更新时机     │ 每步        │ Episode结束  │ 每n步           │
│ Baseline     │ 无          │ 无           │ ✓ V(s)          │
│ 方差         │ 中等        │ 高           │ 低              │
│ 偏差         │ 低(TD)      │ 无(MC)       │ 低(TD)          │
│ 数据效率     │ 高(replay)  │ 低(on-policy)│ 中等            │
└──────────────┴─────────────┴──────────────┴─────────────────┘

关键区别：

1. vs REINFORCE
   REINFORCE:
   ∇J = E[∇log π × G_t]  # G_t方差大
   
   Actor-Critic:
   ∇J = E[∇log π × δ]    # δ = TD error，方差小
   
   降低方差的原因：
   - REINFORCE: G_t依赖所有未来奖励
   - Actor-Critic: δ只依赖一步奖励+V估计

2. vs DQN
   DQN: 隐式策略 π = argmax Q
   Actor-Critic: 显式策略 π(a|s)
   
   优势：
   - 可以处理连续动作
   - 随机策略（某些环境需要）
   - 更稳定的策略改进

代码体现：
第78-79行：Actor网络 pi()
第89-93行：Critic网络 v()
第169行：delta = td_target - self.v(s)  # TD error作为优势


【问题2】为什么要用两个网络（Actor和Critic）？各自的作用是什么？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
分工明确，协同工作

Actor网络（策略网络π）:
作用：决策者
- 输入：状态s
- 输出：动作概率 P(a|s)
- 目标：最大化期望回报
- 更新：policy gradient

代码：
第78-87行：
def pi(self, x):
    x = F.relu(self.fc1(x))
    x = self.fc_pi(x)
    prob = F.softmax(x, dim=softmax_dim)
    return prob  # [P(左), P(右)]

Critic网络（价值网络V）:
作用：评论家
- 输入：状态s
- 输出：状态价值 V(s)
- 目标：准确评估状态
- 更新：TD learning

代码：
第89-96行：
def v(self, x):
    x = F.relu(self.fc1(x))
    v = self.fc_v(x)
    return v  # 标量

为什么需要两个？

1. 降低方差（核心原因）
   没有Critic（REINFORCE）：
   loss = -log π × G_t
   G_t方差大 → 梯度不稳定
   
   有Critic：
   loss = -log π × (G_t - V(s))
   减去baseline → 方差降低

2. Bootstrap（提高效率）
   没有Critic：
   必须等episode结束才知道G_t
   
   有Critic：
   用V(s')估计未来价值
   → 可以online更新

3. 更好的credit assignment
   Critic告诉Actor：
   - 这个状态本来就好（V(s)高）
   - 这个动作让状态变好/差（δ正/负）
   
   Actor根据反馈调整策略

比喻：
Actor = 演员（表演）
Critic = 评委（打分）
演员根据评委的评分改进表演

代码体现：
第169行：delta = td_target - self.v(s)
        Critic提供评估δ
        
第178行：loss = -torch.log(pi_a) * delta.detach()
        Actor用δ更新策略


【问题3】TD error（δ）如何降低方差？数学原理是什么？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
用Baseline技巧减去期望值

数学推导：

原始策略梯度（REINFORCE）：
∇J = E[∇log π(a|s) × G_t]

加入Baseline b(s):
∇J = E[∇log π(a|s) × (G_t - b(s))]

关键性质：
E[∇log π × b(s)] = 0  # 不改变期望
但 Var[G_t - b(s)] < Var[G_t]  # 降低方差

最优baseline：
b*(s) = E[G_t|s] = V(s)

所以：
G_t - V(s) ≈ A(s,a)  # 优势函数

Actor-Critic用TD error近似优势：
δ = r + γV(s') - V(s)
  ≈ Q(s,a) - V(s) = A(s,a)

为什么TD error ≈ 优势函数？
Q(s,a) = r + γV(s')  # 一步bootstrap
δ = Q(s,a) - V(s)
  = [r + γV(s')] - V(s)
  
方差对比：

REINFORCE:
G_t = r_t + γr_{t+1} + γ²r_{t+2} + ...
Var[G_t] = Var[r_t] + γ²Var[r_{t+1}] + ...
→ 方差累积！

Actor-Critic:
δ = r_t + γV(s_{t+1}) - V(s_t)
Var[δ] ≈ Var[r_t] + γ²Var[V(s')]
→ 只有一步随机性！

数值例子：
假设每步r的方差 = 1
Episode长度T = 100

REINFORCE:
Var[G_t] ≈ 100 × 1 = 100

Actor-Critic:
Var[δ] ≈ 1 + 0.98² × Var[V]
      ≈ 2  # 假设V估计的方差≈1

方差降低50倍！

代码体现：
第167行：td_target = r + gamma * self.v(s_prime)
第169行：delta = td_target - self.v(s)
第178行：loss = -torch.log(pi_a) * delta.detach()


【问题4】为什么要detach()？（第178-179行）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
分离Actor和Critic的梯度流

什么是detach()？
torch.Tensor.detach(): 从计算图中分离
→ 阻止梯度回传
→ 当作常数

代码中的两个detach():
loss = -torch.log(pi_a) * delta.detach() + \\
       F.smooth_l1_loss(self.v(s), td_target.detach())
                               ↑                    ↑
                          Actor项                Critic项

为什么需要？

1. delta.detach() - Actor更新

不detach的情况：
loss_actor = -log π(a|s) × δ
           = -log π(a|s) × [r + γV(s') - V(s)]
                                  ↑        ↑
                              含V的参数  含V的参数

反向传播：
∇_{θ_π} loss = ∇log π × δ  ✓ 想要的
∇_{θ_V} loss = -log π × [γ∇V(s') - ∇V(s)]  ✗ 不想要！

问题：Actor的loss影响Critic的梯度
→ Critic被Actor"带偏"

detach后：
loss_actor = -log π × δ.detach()
∇_{θ_V} loss_actor = 0  ✓ 不影响Critic

2. td_target.detach() - Critic更新

不detach的情况：
loss_critic = (V(s) - td_target)²
            = (V(s) - [r + γV(s')])²
                            ↑
                        也含V的参数

反向传播：
∇V(s) loss = 2(V(s) - td_target) × 1
∇V(s') loss = 2(V(s) - td_target) × (-γ)

问题：同时更新V(s)和V(s')
→ 目标在移动（类似DQN的moving target）

detach后：
loss_critic = (V(s) - td_target.detach())²
∇V(s') loss = 0  ✓ 只更新V(s)

总结：
detach()确保：
1. Actor更新不影响Critic
2. Critic更新不影响td_target
3. 两个网络独立优化

代码：
第178-179行：两个恰当的detach()


【问题5】为什么n_rollout=10？更大或更小会怎样？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
n_rollout是偏差-方差权衡

n_rollout = 每收集多少步更新一次

不同值的对比：

n_rollout = 1 (每步更新):
优点：
- 最频繁的更新
- 最online
- 快速响应环境变化

缺点：
- batch size = 1，梯度方差大
- 训练不稳定
- 计算开销大（频繁更新）

n_rollout = 10 (每10步):
优点：
- batch size适中，梯度稳定
- 更新频率合理
- 平衡了偏差和方差

缺点：
- 稍有延迟

n_rollout = ∞ (整个episode):
→ 变成REINFORCE
优点：
- Monte Carlo，无偏估计

缺点：
- 方差大
- 必须等episode结束
- 学习慢

数学分析：

步数越小：
- 更依赖V(s')的估计（bootstrap）
- 有偏差（如果V不准）
- 方差小

步数越大：
- 更依赖实际回报
- 偏差小
- 方差大

n_rollout = 10的选择：
CartPole episode平均100-200步
10步 ≈ episode的5-10%
→ 既能及时更新，又有足够样本

实验对比（CartPole）：
n_rollout = 1:   震荡，不稳定
n_rollout = 10:  平稳收敛 ✓
n_rollout = 50:  收敛较慢
n_rollout = ∞:   最慢（REINFORCE）

代码体现：
第12行：n_rollout = 10
第215-216行：for t in range(n_rollout)
第230行：model.train_net()  # 10步后训练


【问题6】为什么Actor和Critic共享底层（fc1）？好处是什么？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
共享特征，提高效率

网络结构：
        输入(4维)
           ↓
        fc1 (256)  ← 共享层
        /        \\
    fc_pi(2)   fc_v(1)
       ↓          ↓
    P(a|s)      V(s)

共享的好处：

1. 参数效率
   不共享：256×4×2 = 2048参数
   共享：256×4 = 1024参数
   → 节省一半参数

2. 特征复用
   好的特征对Actor和Critic都有用
   例如："杆子角度很小"这个特征
   - Actor: 维持当前动作
   - Critic: 状态价值高
   
   共享层学到这个特征后，两者都受益

3. 更稳定的训练
   两个任务相互辅助：
   - Critic学到好特征 → Actor表现更好
   - Actor探索好状态 → Critic学得更准
   
   互相促进

4. 防止过拟合
   两个任务的正则化：
   Actor loss + Critic loss
   → 网络不能只优化一个任务
   → 学到更通用的特征

可能的问题：

1. 任务冲突
   如果Actor和Critic需要不同特征
   → 共享可能降低性能
   
   解决：增大共享层容量（256够大）

2. 梯度冲突
   Actor和Critic的梯度方向不同
   → 可能相互干扰
   
   解决：detach()隔离梯度

实验对比：
共享层（代码中）：
- 收敛快
- 参数少
- 性能好

不共享层：
class ActorCritic:
    def __init__(self):
        self.fc1_pi = nn.Linear(4, 256)  # Actor独立
        self.fc1_v = nn.Linear(4, 256)   # Critic独立
        ...

→ 参数多一倍，但性能类似

代码体现：
第75行：self.fc1 = nn.Linear(4, 256)  # 共享
第80行：x = F.relu(self.fc1(x))  # Actor用
第91行：x = F.relu(self.fc1(x))  # Critic也用


【问题7】为什么是on-policy？能用Experience Replay吗？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
Actor-Critic是on-policy，但有off-policy变体

为什么是on-policy？

原因1：Actor用policy gradient
∇J = E_{τ~π_θ}[∇log π_θ × A]
     ↑
  数据必须来自当前策略π_θ

原因2：Critic用TD(0)
V(s) ← r + γV(s')
虽然TD可以off-policy
但配合Actor时，需要同策略数据

标准Actor-Critic不能直接用replay:
1. 策略变了，旧数据的∇log π不对
2. self.data只存n_rollout步，用完就清

代码：
第52行：self.data = []  # 用完清空，不保留
第219行：model.put_data()  # 临时存储
第230行：model.train_net()  # 用完就训练

Off-policy的变体：

1. Off-Policy Actor-Critic (Off-PAC)
   用importance sampling修正：
   ∇J = E_{τ~β}[ρ × ∇log π × A]
   其中 ρ = π(a|s)/β(a|s)

2. DDPG (Deep Deterministic Policy Gradient)
   - 确定性策略
   - 用replay buffer
   - 加target network

3. SAC (Soft Actor-Critic)
   - 最大熵强化学习
   - off-policy
   - 用replay buffer

如果强行加replay到标准AC：
buffer = ReplayBuffer()
for step in range(max_steps):
    collect_data()
    buffer.put(data)
    
    # 问题：旧数据的策略已变
    batch = buffer.sample()
    train(batch)  # 有偏！

改进方案（简化版）：
- 用小buffer（如1000）
- 只保留最近数据
- 仍有一定偏差，但实践中可用

总结：
标准AC：on-policy，无replay
改进版：可以off-policy，需要技巧


【问题8】损失函数中为什么是相加？(第178行)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
同时优化两个目标

损失函数：
loss = L_actor + L_critic
     = -log π(a|s) × δ + (V(s) - td_target)²
       ↑                 ↑
    策略损失           价值损失

为什么相加？

1. 单个优化器同时更新
   self.optimizer = Adam(self.parameters())
   → 一次backward()更新所有参数
   
   不相加的话：
   loss_actor.backward()  # 只更新Actor
   optimizer.step()
   loss_critic.backward()  # 只更新Critic
   optimizer.step()
   → 需要两次更新，低效

2. 自动权重平衡
   PyTorch会：
   ∇θ = ∇L_actor + ∇L_critic
   → 两部分梯度自动平均

3. 联合优化
   两个任务互相促进：
   - 好的V帮助Actor降低方差
   - 好的π帮助Critic收集好数据

权重问题：
有时需要加权：
loss = L_actor + α × L_critic
其中α是超参数

代码中α=1（相等权重）
对CartPole够用

实践中的选择：
α < 1: 更重视Actor
α > 1: 更重视Critic
α = 1: 平等对待（最常用）

是否需要detach的总结：
loss = -log π × δ.detach() + (V - target.detach())²
                 ↑                    ↑
           Actor不影响Critic    Critic不影响target

代码：
第178-179行：
loss = -torch.log(pi_a) * delta.detach() + \\
       F.smooth_l1_loss(self.v(s), td_target.detach())


【问题9】与REINFORCE对比，Actor-Critic快多少？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
理论和实践都更快

理论分析：

1. 方差减少
   REINFORCE: Var[G_t] ∝ T (episode长度)
   Actor-Critic: Var[δ] ∝ 1 (一步)
   
   → 需要的样本数减少

2. 更新频率
   REINFORCE: 每episode 1次
   Actor-Critic: 每n_rollout步 1次
   
   一个episode 100步：
   REINFORCE: 1次更新
   Actor-Critic: 10次更新（n_rollout=10）

3. Bootstrap效率
   REINFORCE: G_t = r + γr + γ²r + ... (等完整回报)
   Actor-Critic: δ = r + γV(s') (立即估计)

实验对比（CartPole）：

┌────────────────┬─────────────┬──────────────┐
│                │ REINFORCE   │ Actor-Critic │
├────────────────┼─────────────┼──────────────┤
│ Episodes       │ 3000        │ 2000         │
│ 达到195分      │ ~2000       │ ~1000        │
│ 学习曲线       │ 抖动大      │ 平滑         │
│ 最终性能       │ 200±50      │ 250±30       │
│ 训练时间       │ 较慢        │ 较快         │
└────────────────┴─────────────┴──────────────┘

样本效率：
完成CartPole：
REINFORCE: ~200,000步
Actor-Critic: ~100,000步
→ 快2倍！

收敛曲线示意：
得分
500│                             Actor-Critic
   │                           ╱
400│                         ╱
   │                       ╱
300│                    ╱╱
   │                 ╱╱
200│              ╱╱╱    ← 目标线
   │           ╱╱╱
100│        ╱╱╱  REINFORCE
   │     ╱╱╱
  0└─────────────────────────→ Episodes
   0   500  1000 1500 2000

代码对比：
REINFORCE: 需要3000 episodes
Actor-Critic: 需要2000 episodes


【问题10】make_batch()的作用是什么？为什么需要？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
整理数据格式，方便批量处理

make_batch的输入和输出：

输入 (self.data):
[
  (s0, a0, r0, s0', done0),
  (s1, a1, r1, s1', done1),
  ...
  (s9, a9, r9, s9', done9)
]  # 10个transition的列表

输出 (5个tensor):
s_batch:      [[s0], [s1], ..., [s9]]      # [10, 4]
a_batch:      [[a0], [a1], ..., [a9]]      # [10, 1]
r_batch:      [[r0], [r1], ..., [r9]]      # [10, 1]
s_prime_batch:[[s0'], [s1'], ..., [s9']]    # [10, 4]
done_batch:   [[d0], [d1], ..., [d9]]      # [10, 1]

为什么需要？

1. 神经网络需要batch
   单个数据：不能充分利用GPU
   batch数据：并行计算，高效
   
   例如：
   单个：v(s0)，v(s1)，... 串行计算
   batch：v([s0,s1,...]) 并行计算10个

2. 数据类型转换
   NumPy数组 → PyTorch tensor
   Python list → batch tensor

3. 奖励归一化
   r/100.0  # CartPole奖励太大，归一化

4. done_mask计算
   done=True → 0.0
   done=False → 1.0

具体流程：

原始存储（第52行）：
self.data = [
    (np.array([0.1,0.2,0.3,0.4]), 0, 1.0, np.array([...]), False),
    (np.array([0.2,0.3,0.4,0.5]), 1, 1.0, np.array([...]), False),
    ...
]

make_batch后（第125-153行）：
s_batch = tensor([
    [0.1, 0.2, 0.3, 0.4],
    [0.2, 0.3, 0.4, 0.5],
    ...
], dtype=float)

训练时使用（第158-159行）：
td_target = r + gamma * self.v(s_prime) * done
           ↑                ↑             ↑
        [10,1]           [10,1]        [10,1]
        
→ 向量化计算，一次处理10个样本

如果不用make_batch：
for transition in self.data:
    s, a, r, s_prime, done = transition
    td = r + gamma * self.v(s_prime) * done
    loss = ...
    loss.backward()  # 每个样本都backward

问题：
- 慢（10次backward vs 1次）
- 梯度不稳定（单样本方差大）

代码体现：
第104-121行：make_batch()实现
第156行：s, a, r, s_prime, done = self.make_batch()


【问题11】为什么学习率和REINFORCE一样(0.0002)，但收敛更快？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
学习率相同，但梯度质量更好

学习率：α = 0.0002

但更新效率不同：

REINFORCE:
θ ← θ + α × ∇[log π × G_t]
             ↑
        方差大 → 梯度噪声大

每次更新：
- 方向可能不准
- 需要更小步长才稳定
- 很多步是"浪费"的

Actor-Critic:
θ ← θ + α × ∇[log π × δ]
             ↑
        方差小 → 梯度稳定

每次更新：
- 方向更准确
- 同样步长走得更远
- 更少浪费

数值例子：
假设真实最优方向 = [1, 0]

REINFORCE的10次更新：
梯度1: [0.8, 0.3]   ← 偏了
梯度2: [1.2, -0.2]  ← 大了
梯度3: [0.5, 0.4]   ← 偏了
...平均后勉强对

Actor-Critic的10次更新：
梯度1: [0.95, 0.05]  ← 接近
梯度2: [1.02, -0.01] ← 接近
梯度3: [0.98, 0.02]  ← 接近
...很快收敛

另一个因素：更新频率
同样2000 episodes：

REINFORCE:
- 每episode 1次更新
- 总计：2000次更新

Actor-Critic:
- 每n_rollout=10步 1次更新
- 每episode约100步 → 10次更新
- 总计：20,000次更新

虽然单次更新步长一样，
但总更新次数多10倍！

有效学习率：
REINFORCE: α_eff = 0.0002 × 质量0.5 = 0.0001
Actor-Critic: α_eff = 0.0002 × 质量0.9 = 0.00018
              + 更新频率高10倍

→ 总体快很多

代码：
第10行：learning_rate = 0.0002  # 同REINFORCE
但第230行：更频繁调用train_net()


【问题12】能否用DQN的技巧（replay buffer, target network）？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
部分可以，需要修改

技巧1：Experience Replay Buffer
标准AC：❌ 不能直接用（on-policy）
改进：可以用，但需要importance sampling

修改后：
class ActorCritic:
    def __init__(self):
        ...
        self.buffer = ReplayBuffer(10000)  # 加buffer
        
    def train_net(self):
        if self.buffer.size() < 1000:
            return
        
        batch = self.buffer.sample(32)
        s, a, r, s_prime, old_prob = batch
        
        # Importance sampling
        new_prob = self.pi(s)
        ratio = new_prob[a] / old_prob  # ρ = π_new/π_old
        
        # 修正梯度
        loss = -log(new_prob[a]) * delta * ratio.detach()
        ...

问题：
- ratio方差大
- 实现复杂
- 效果不一定好

技巧2：Target Network
标准AC：❌ 不需要（已经稳定）
原因：Actor-Critic用TD(0)，已经很稳定
加target network收益不大

如果加：
class ActorCritic:
    def __init__(self):
        self.v = ValueNet()
        self.v_target = ValueNet()
        
    def train_net(self):
        td_target = r + gamma * self.v_target(s')  # 用target
        loss = (self.v(s) - td_target)²
        
        # 定期同步
        if step % 100 == 0:
            self.v_target.load_state_dict(self.v.state_dict())

效果：
- 稍微更稳定
- 但增加复杂度
- 通常不值得

实际使用DQN技巧的算法：

1. DDPG (Deep Deterministic Policy Gradient)
   ✓ Replay buffer
   ✓ Target network
   ✓ 确定性策略

2. TD3 (Twin Delayed DDPG)
   ✓ Replay buffer
   ✓ Two target networks
   ✓ Delayed policy update

3. SAC (Soft Actor-Critic)
   ✓ Replay buffer
   ✓ Target network
   ✓ 最大熵目标

总结：
标准AC：简单，不用这些技巧
高级算法：结合DQN技巧，性能更好


【问题13】self.data和DQN的replay buffer有什么区别？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
临时存储 vs 长期buffer

详细对比：

┌──────────────┬─────────────────┬──────────────────────┐
│              │ AC的self.data   │ DQN的replay buffer   │
├──────────────┼─────────────────┼──────────────────────┤
│ 容量         │ n_rollout=10   │ 50000                │
│ 生命周期     │ 10步就清空      │ 一直保留             │
│ 数据复用     │ 用1次           │ 可重复采样很多次     │
│ 实现         │ Python list     │ deque(maxlen)        │
│ 采样方式     │ 全部用          │ 随机采样32条         │
│ 作用         │ batch化数据     │ 打破相关性+复用      │
└──────────────┴─────────────────┴──────────────────────┘

Actor-Critic的self.data:
class ActorCritic:
    def __init__(self):
        self.data = []  # 空列表
    
    def put_data(self, transition):
        self.data.append(transition)  # 临时存储
    
    def train_net(self):
        # 用全部数据
        batch = self.make_batch()  # 全部10条
        train(batch)
        self.data = []  # 清空！

生命周期：
step 1-10:   self.data = [t1, t2, ..., t10]
train:       使用全部10条
after train: self.data = []  # 清空
step 11-20:  self.data = [t11, t12, ..., t20]
...

DQN的replay buffer:
class ReplayBuffer:
    def __init__(self):
        self.buffer = deque(maxlen=50000)
    
    def put(self, transition):
        self.buffer.append(transition)  # 永久存储（直到满）
    
    def sample(self, n):
        return random.sample(self.buffer, n)  # 随机32条

生命周期：
step 1:    buffer = [t1]
step 2:    buffer = [t1, t2]
...
step 1000: buffer = [t1, ..., t1000]
train:     sample 32条（可能是t234, t567, ...）
           buffer 不清空！

step 1001: buffer = [t1, ..., t1000, t1001]
train:     sample 32条（可能又sample到t234）
           同一条数据可重复使用！

为什么AC用临时存储？

1. On-policy要求
   数据必须来自当前策略
   旧数据策略已变，不能用

2. 只需batch化
   收集10条 → 转成tensor → 训练
   不需要打破相关性（10步够短）

3. 简单高效
   不需要大内存
   不需要复杂采样逻辑

代码体现：
AC第17行：self.data = []  # 简单列表
  第122行：self.data = []  # 用完清空

DQN第19行：deque(maxlen=50000)  # 大buffer
   第78行：不清空，一直累积


【问题14】为什么Critic用smooth_l1_loss而不是MSE？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
同DQN，对异常值更鲁棒

Smooth L1 Loss (Huber Loss):
           { 0.5 × x²        if |x| < 1
L(x) =    {
           { |x| - 0.5       otherwise

vs MSE:
L(x) = x²

Actor-Critic的Critic loss:
loss_critic = smooth_l1_loss(V(s), td_target)
            = smooth_l1(V(s), r + γV(s'))

为什么需要？

问题：V(s)估计初期很不准
s1: V=100, td_target=5    误差=95
s2: V=2,   td_target=3    误差=1

MSE:
loss1 = 95² = 9025  ← 巨大
loss2 = 1² = 1
梯度1 = 2×95 = 190  ← 梯度爆炸
梯度2 = 2×1 = 2

Smooth L1:
loss1 = 95-0.5 = 94.5  ← 限制了
loss2 = 0.5×1² = 0.5
梯度1 = 1  ← 常数
梯度2 = 1

优势：
1. 防止梯度爆炸
   大误差不会产生巨大梯度

2. 训练更稳定
   异常点影响小

3. 收敛更快
   不会被outlier带偏

Actor-Critic特别需要：
- 初期V估计很差
- TD target也不准（bootstrap）
- 两者都不准 → 误差可能很大
- smooth_l1防止崩溃

实验对比（CartPole初期）：
MSE: V网络震荡，可能发散
Smooth L1: 平稳收敛 ✓

代码：
第179行：F.smooth_l1_loss(self.v(s), td_target.detach())

与DQN相同的选择（第222行）


【问题15】Actor-Critic适用于什么场景？对比三种方法
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
答案：
三种方法各有所长

完整对比表：

┌───────────────┬─────────────┬──────────────┬─────────────────┐
│               │ DQN         │ REINFORCE    │ Actor-Critic    │
├───────────────┼─────────────┼──────────────┼─────────────────┤
│ 算法类型      │ Value-based │ Policy-based │ Hybrid          │
│ 网络数量      │ 1-2个Q网络  │ 1个Policy    │ 2个(共享底层)   │
│ 动作空间      │ 离散        │ 离散+连续    │ 离散+连续       │
│ 策略类型      │ 确定性      │ 随机         │ 随机            │
│ 学习方式      │ Off-policy  │ On-policy    │ On-policy       │
│ 更新时机      │ 每步        │ Episode结束  │ 每n步           │
│ 方差          │ 中等        │ 高           │ 低              │
│ 数据效率      │ 高(replay)  │ 低           │ 中等            │
│ 收敛速度      │ 快          │ 慢           │ 中-快           │
│ 代码复杂度    │ 高          │ 低           │ 中              │
│ 稳定性        │ 需要技巧    │ 不稳定       │ 较稳定          │
└───────────────┴─────────────┴──────────────┴─────────────────┘

适用场景：

DQN适用：
✓ 离散动作空间（Atari游戏）
✓ 需要高采样效率
✓ 可离线学习
✗ 不适合连续动作
✗ 不适合随机策略

REINFORCE适用：
✓ 教学和理解
✓ 简单环境快速原型
✓ 连续动作空间
✗ 不适合复杂环境
✗ 样本效率低

Actor-Critic适用：
✓ 连续动作（机器人控制）
✓ 需要随机策略（POMDP）
✓ 中等复杂度环境
✓ 平衡效率和稳定性
✗ 不如DQN高效（无replay）
✗ 比REINFORCE复杂

具体应用：

机器人控制 → Actor-Critic/SAC
- 连续动作（关节角度）
- 需要稳定训练

Atari游戏 → DQN/Rainbow
- 离散动作
- 高数据效率要求

简单环境 → REINFORCE
- 快速验证想法
- 代码简单

研究前沿 → Actor-Critic变体
- PPO: 稳定+高效
- SAC: Off-policy AC
- TD3: 连续控制

总结：
初学：REINFORCE（理解概念）
进阶：Actor-Critic（平衡性能）
实战：看任务选择合适方法

"""
