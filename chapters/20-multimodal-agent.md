## 第二十章 多模态与 Agent Loop

> "强化学习的下一个前沿不是单次问答，而是让模型在环境中持续交互、多步推理。verl 的 experimental 模块正是为此而生。"

### 20.1 实验性功能概览

verl 在 `verl/experimental/` 目录下孵化了多项前沿功能，涵盖多步 Agent 推理、视觉-语言-动作模型（VLA）、全异步训练等方向。这些模块尚未纳入稳定 API，但已具备完整可运行的实现。

`# 文件: verl/experimental/ 目录结构`

| 子目录 | 功能 | 关键文件 |
|--------|------|----------|
| `agent_loop/` | 多步 Agent 推理循环 | `agent_loop.py`、`tool_agent_loop.py` |
| `vla/` | Vision-Language-Action 机器人控制 | `env_loop.py`、`fsdp_workers.py` |
| `fully_async_policy/` | 全异步策略训练 | `fully_async_trainer.py`、`message_queue.py` |
| `reward_loop/` | 流式奖励计算 | 与 Agent Loop 配合使用 |
| `dynamic_dataset/` | 动态数据集 | 运行时扩充训练数据 |

为什么放在 experimental 而非核心目录？因为这些功能的 API 仍在快速迭代中，框架希望在保持主干稳定的同时，为研究者提供可实验的最新能力。此外，experimental 目录还包含 `separation/`（推理训练分离部署）和 `one_step_off_policy/`（单步 off-policy 训练）等子模块，体现了 verl 对多种训练范式的广泛探索。

### 20.2 Agent Loop 多步推理

Agent Loop 是 verl 实现多步工具调用与推理的核心机制。其核心抽象是 `AgentLoopBase`，定义了一个异步循环：模型生成 token → 解析工具调用 → 执行工具 → 将结果拼回对话 → 继续生成。

`# 文件: verl/experimental/agent_loop/agent_loop.py L236-268`

`AgentLoopBase` 接收完整的训练器配置、一个 `AsyncLLMServerManager`（负责负载均衡的推理服务管理器）、tokenizer 和 processor。子类只需实现 `run()` 方法，定义具体的交互逻辑。基类还内置了 `apply_chat_template()` 和 `process_vision_info()` 两个辅助方法，前者将多轮对话消息转换为模型输入的 token 序列，后者从消息中提取图片和视频等多模态数据。这种设计将通用的模板处理逻辑上提到基类，让子类专注于环境交互的业务逻辑。

推理服务的负载均衡通过 `GlobalRequestLoadBalancer` 实现，这是一个 Ray remote actor，采用最少在途请求（least-in-flight）策略，并提供粘性会话（sticky session）——同一对话的多轮请求始终路由到同一服务器，从而利用 prefix caching 加速。

`# 文件: verl/experimental/agent_loop/agent_loop.py L57-89`

`AgentLoopOutput` 记录了一次完整交互的所有信息：`prompt_ids`、`response_ids`、`response_mask`（区分模型生成与工具返回的 token）、`response_logprobs`、多模态数据以及 `num_turns`。`response_mask` 的设计尤为关键——训练时只对模型生成的 token 计算策略梯度，工具返回的 token 虽参与上下文但不贡献 loss。

`# 文件: verl/experimental/agent_loop/agent_loop.py L177-199`

Agent Loop 还提供了注册表模式，允许用户通过 `@register` 装饰器注册自定义的 Agent Loop 实现，然后在配置中按名称引用。框架内置了 `single_turn_agent_loop.py`（单轮工具调用）和 `tool_agent_loop.py`（多轮工具代理）两种实现，分别适用于简单函数调用和复杂的多步工具链场景。注册表内部使用 Hydra 的 `_target_` 机制实现延迟实例化，配置文件只需指定 Agent 名称即可。

`# 文件: verl/experimental/agent_loop/agent_loop.py L378-389`

`AgentLoopWorker` 是实际执行 Agent Loop 的工作单元。它接收一批对话消息，为每条消息创建独立的异步任务，并行执行多个 Agent Loop 实例。Worker 内部维护了 `AsyncLLMServerManager` 和 `RolloutTraceConfig`，前者管理多个推理服务的负载分配，后者提供详细的推理追踪日志，便于调试多步推理过程中的问题。

`# 文件: verl/experimental/agent_loop/agent_loop.py L392-449`

### 20.3 VLA（Vision-Language-Action）

VLA 模块将强化学习训练扩展到机器人控制场景。其核心是 `EnvLoop` 类，管理模型与向量化物理仿真环境之间的交互。

`# 文件: verl/experimental/vla/env_loop.py L30-59`

`EnvLoop` 接收两个 `RayWorkerGroup`：一个负责环境仿真（`env_wg`），另一个负责模型推理（`rollout_wg`）。交互过程中，它通过 `pipeline_stage_num` 将环境分批，实现流水线并行——当一批环境等待模型推理时，另一批环境可以并行执行物理仿真步进。

为什么采用这种设计？机器人仿真器（如 LIBERO、Isaac）的单步计算开销远大于文本环境，流水线设计可以有效隐藏仿真延迟。VLA 目录下还包含对 LIBERO 和 Isaac 等仿真器的封装（`envs/libero_env/`、`envs/isaac_env/`），以及 SAC（Soft Actor-Critic）算法的实现（`sac/`），支持连续动作空间的强化学习。值得注意的是，`EnvLoop` 在 rollout 阶段调用 `rollout_wg.switch_to_rollout()` 切换到推理模式，完成后再调用 `switch_to_train()` 切回训练模式，复用了主框架的混合引擎模式切换机制。这种一致性设计使得 VLA 和文本 RL 训练可以共享大量基础设施代码。

### 20.4 全异步策略训练

传统 PPO 训练是同步的：先 rollout，再计算优势，最后更新参数。`FullyAsyncTrainer` 打破了这一范式，允许推理和训练完全解耦。

`# 文件: verl/experimental/fully_async_policy/fully_async_trainer.py L53-58`

`FullyAsyncTrainer` 继承自 `SeparateRayPPOTrainer`，通过 `MessageQueue` 从异步 rollout 进程获取样本。它显式要求 `hybrid_engine = False`——因为异步模式下推理和训练运行在不同的 GPU 集群上，不再需要同一 Worker 内的模式切换。

`# 文件: verl/experimental/fully_async_policy/fully_async_trainer.py L77-78`

异步训练的核心优势在于吞吐量：训练 GPU 无需等待 rollout 完成即可处理上一批数据，rollout GPU 也无需等待参数更新即可继续采样。代价是策略版本的轻微滞后（off-policy 程度增加），但实验表明在多数场景下性能损失可控。

全异步架构的关键组件是 `MessageQueue`——一个基于 Ray 的跨进程消息队列。Rollout 进程将采样结果写入队列，训练进程从队列中读取样本组装 batch。`detach_utils.py` 中的 `assemble_batch_from_rollout_samples()` 函数负责将零散的 rollout 样本拼装成符合训练要求的完整 batch，包括对齐序列长度、计算 attention mask 等预处理工作。这种解耦设计还天然支持弹性伸缩——可以动态增减 rollout 节点而不影响训练进程。

`# 文件: verl/experimental/fully_async_policy/message_queue.py`

### 本章小结

本章介绍了 verl 实验性模块中的三大前沿方向：Agent Loop 实现了多步工具调用的推理循环，通过负载均衡和粘性会话优化多轮对话性能；VLA 模块将 RL 训练扩展到机器人控制领域，采用流水线设计隐藏仿真延迟；全异步训练通过消息队列解耦推理与训练，显著提升集群利用率。这些模块展示了 verl 框架在 LLM 强化学习领域的前沿探索方向。
