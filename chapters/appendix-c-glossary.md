## 附录 C 名词解释

> "术语的准确理解是深入阅读源码的基础。本附录收录了 verl 框架中涉及的核心术语，按字母顺序排列。"

### A

**Advantage Estimation（优势估计）**
衡量某个动作相对于平均水平"好多少"的指标。在 RLHF 中，优势值 = 实际回报 - 基线值。正优势表示该动作优于平均，负优势表示劣于平均。verl 支持 GAE、GRPO、RLOO 等多种估计方法。

**Agent Loop（智能体循环）**
模型与外部环境（如工具、代码执行器）进行多轮交互的推理循环。模型生成动作（如函数调用），环境返回观测，模型根据观测继续推理，直到完成任务或达到最大步数。

### D

**DataProto（数据协议）**
verl 框架的核心数据传输格式，封装了 `TensorDict`（张量数据）和 `non_tensor_batch`（非张量数据）。所有组件间的数据交换均通过 DataProto 完成，它支持切分、合并、序列化和跨节点传输。

### F

**FSDP（Fully Sharded Data Parallelism，完全分片数据并行）**
PyTorch 原生的分布式训练策略。与传统数据并行（每张 GPU 持有完整模型副本）不同，FSDP 将模型参数、梯度和优化器状态分片存储在各 GPU 上，计算时按需聚合，显著降低单卡显存占用。

**FSDP2**
FSDP 的第二代实现（`torch.distributed._composable.fsdp`），采用更灵活的可组合 API，支持与张量并行、序列并行等策略任意组合。verl 同时支持 FSDP 和 FSDP2 两种后端。

### G

**GAE（Generalized Advantage Estimation，广义优势估计）**
一种平衡偏差和方差的优势估计方法。通过参数 λ（lambda）控制：λ=0 时为高偏差低方差的单步 TD 估计，λ=1 时为低偏差高方差的蒙特卡洛估计。需要 Critic 模型提供价值估计。

**GDPO（Group Distributional Policy Optimization）**
组分布策略优化算法，在 GRPO 基础上引入分布约束，增强训练稳定性。

**GPG（Generalized Policy Gradient，广义策略梯度）**
一种统一的策略梯度框架，可通过不同的超参数配置还原为多种已有算法。

**GRPO（Group Relative Policy Optimization，组相对策略优化）**
DeepSeek 提出的无 Critic 优势估计方法。对同一 prompt 采样多个回答，以组内平均奖励作为基线计算优势值。不需要训练 Critic 模型，显著简化了训练流程。

### H

**HCCL（Huawei Collective Communication Library）**
华为集合通信库，是 Ascend NPU 上 NCCL 的对应物。用于 NPU 集群中的 AllReduce、AllGather 等分布式通信操作。

**Hybrid Engine（混合引擎）**
verl 中将训练和推理引擎部署在同一组 GPU 上的方案。在训练阶段使用 FSDP/Megatron，在推理阶段切换到 vLLM/SGLang，通过权重同步和显存管理实现两种模式的高效切换。

### K

**KL Divergence（KL 散度）**
衡量两个概率分布差异的非对称度量。在 RLHF 中，KL 散度用于约束训练后的策略不偏离参考策略太远，防止模型在奖励信号引导下产生退化行为（如重复输出高奖励模式）。

### M

**Megatron-LM**
NVIDIA 开发的大规模模型训练库，支持张量并行（Tensor Parallelism）、流水线并行（Pipeline Parallelism）和序列并行（Sequence Parallelism）。verl 集成 Megatron 作为超大规模模型的训练后端。

**MindSpeed**
华为开发的基于 Megatron 的 NPU 适配层。通过 `repatch` 机制将 Megatron 的 Transformer 实现替换为 Ascend 芯片优化版本，使 Megatron 训练代码可在 NPU 上运行。

### N

**NCCL（NVIDIA Collective Communications Library）**
NVIDIA 集合通信库，为多 GPU 和多节点通信提供高性能的 AllReduce、Broadcast、AllGather 等原语。是 CUDA 平台分布式训练的标准通信后端。

### O

**OPO（Online Policy Optimization）**
在线策略优化算法，在 verl 中作为优势估计器的一种实现。

### P

**PPO（Proximal Policy Optimization，近端策略优化）**
OpenAI 提出的强化学习算法，通过裁剪（clipping）目标函数限制每次策略更新的幅度，确保训练稳定性。PPO 是当前 RLHF 训练最广泛使用的算法之一。

### R

**Ray**
UC Berkeley 开发的分布式计算框架。verl 使用 Ray 进行集群资源管理、远程函数调用和 Actor 编排。Ray 的 remote actor 模式非常适合 RLHF 训练中多角色（Actor、Critic、Rollout、Reward）的协同调度。

**REINFORCE++**
REINFORCE 算法的改进版本，通过引入基线减少方差。verl 支持带基线（`reinforce_plus_plus_baseline`）和不带基线（`reinforce_plus_plus`）两种变体。

**ReMax**
一种基于最大奖励回答作为基线的优势估计方法，不需要 Critic 模型。

**RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）**
将人类偏好转化为奖励信号，用强化学习方法优化语言模型的训练范式。典型流程包括：SFT（监督微调）→ 奖励模型训练 → PPO/GRPO 策略优化。

**RLOO（REINFORCE Leave-One-Out）**
一种无 Critic 的优势估计方法。对同一 prompt 的 K 个回答，以其余 K-1 个回答的平均奖励作为当前回答的基线，有效降低方差。

**Rollout（推理采样）**
在 RL 训练中，使用当前策略与环境交互生成轨迹（trajectory）的过程。在 LLM 场景下，rollout 就是用当前模型对 prompt 生成回答的推理过程。

### S

**Single Controller（单控制器）**
verl 的分布式架构模式。一个中心化的控制器进程负责编排所有 Worker 的工作流程，Worker 只负责执行指令。这种设计简化了分布式状态管理，使训练逻辑集中在一处。

### T

**TensorDict**
PyTorch 的张量字典容器（来自 `tensordict` 库），支持批量操作、切片和序列化。verl 的 DataProto 使用 TensorDict 存储所有张量数据。

### V

**VLA（Vision-Language-Action，视觉-语言-动作）**
将视觉感知、语言理解和动作执行结合的多模态模型架构，常用于机器人控制。verl 的 VLA 模块支持在物理仿真环境中训练此类模型。

**vLLM**
UC Berkeley 开发的高性能 LLM 推理引擎，使用 PagedAttention 技术高效管理 KV cache。verl 集成 vLLM 作为默认的 rollout 推理后端。
