## 附录 B 核心类型速查

> "快速定位关键类的定义位置和用途，是高效阅读源码的前提。本附录汇总了 verl 框架中最重要的类型定义。"

### B.1 数据与协议

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `DataProto` | `verl/protocol.py` L317 | 核心数据容器，封装 TensorDict 和非张量数据，是所有组件间传递数据的统一协议 |
| `DataProtoItem` | `verl/protocol.py` L309 | DataProto 的单条数据视图 |
| `DataProtoFuture` | `verl/protocol.py` L1173 | DataProto 的延迟求值版本，用于异步数据传输 |
| `DataProtoConfig` | `verl/protocol.py` L66 | DataProto 的序列化配置元类 |

### B.2 配置

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `BaseConfig` | `verl/base_config.py` L22 | 所有配置 dataclass 的基类，提供类似 DictConfig 的字典式访问接口 |
| `AlgoConfig` | `verl/trainer/config/algorithm.py` | 算法超参数配置（gamma、lam、adv_estimator 等） |
| `KLControlConfig` | `verl/trainer/config/algorithm.py` L26 | KL 散度控制配置（固定/自适应系数） |
| `CheckpointConfig` | `verl/trainer/config/config.py` L24 | Checkpoint 保存与加载配置 |
| `BaseModelConfig` | `verl/trainer/config/config.py` L62 | 模型路径、tokenizer、LoRA 等基础模型配置 |
| `ModuleConfig` | `verl/trainer/config/config.py` L84 | 外部 Python 模块加载配置 |

### B.3 Worker 与分布式

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `Worker` | `verl/single_controller/base/worker.py` L76 | Worker 基类，提供分布式环境信息（rank、world_size 等） |
| `WorkerHelper` | `verl/single_controller/base/worker.py` L50 | Worker 辅助类，管理设备和通信组初始化 |
| `WorkerGroup` | `verl/single_controller/base/worker_group.py` L123 | 一组 Worker 的抽象，提供批量调度和通信接口 |
| `RayResourcePool` | `verl/single_controller/ray/base.py` | Ray 资源池，管理 GPU/NPU 资源分配 |
| `RayWorkerGroup` | `verl/single_controller/ray/base.py` | 基于 Ray 的 WorkerGroup 实现，支持远程方法调用 |
| `ResourcePoolManager` | `verl/trainer/ppo/ray_trainer.py` | 管理多个资源池的分配映射，支持角色到资源的绑定 |

### B.4 训练引擎

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `BaseEngine` | `verl/workers/engine/base.py` L29 | 训练引擎抽象基类，定义 train/generate/save/load 接口 |
| `BaseEngineCtx` | `verl/workers/engine/base.py` L229 | 引擎上下文管理器，处理训练/推理模式切换 |
| `EngineRegistry` | `verl/workers/engine/base.py` L264 | 引擎注册表，按 model_type/backend/device 三级索引管理引擎类 |
| `MegatronEngineWithLMHead` | `verl/workers/engine/megatron/transformer_impl.py` L702 | Megatron 后端语言模型引擎 |
| `MindspeedEngineWithLMHead` | `verl/workers/engine/mindspeed/transformer_impl.py` L34 | NPU MindSpeed 后端语言模型引擎 |

### B.5 Actor / Critic / Rollout

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `BasePPOActor` | `verl/workers/actor/base.py` L27 | PPO Actor 抽象基类，定义 compute_log_prob 和 update_policy 接口 |
| `BasePPOCritic` | `verl/workers/critic/base.py` L27 | PPO Critic 抽象基类，定义 compute_values 和 update_critic 接口 |
| `BaseRollout` | `verl/workers/rollout/base.py` L29 | Rollout 抽象基类，定义 resume/update_weights/release/generate_sequences 接口 |
| `RolloutReplica` | `verl/workers/rollout/replica.py` L70 | Rollout 副本抽象，用于 Agent Loop 场景的独立推理服务 |

### B.6 训练器

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `RayPPOTrainer` | `verl/trainer/ppo/ray_trainer.py` | PPO 训练主循环，编排 Actor/Critic/Rollout/Reward 的协同工作 |
| `TaskRunner` | `verl/trainer/main_ppo.py` L108 | Ray remote actor，在分布式环境中执行训练任务 |
| `FullyAsyncTrainer` | `verl/experimental/fully_async_policy/fully_async_trainer.py` L54 | 全异步 PPO 训练器，解耦推理与训练 |

### B.7 实验性功能

| 类名 | 文件路径 | 用途 |
|------|----------|------|
| `AgentLoopBase` | `verl/experimental/agent_loop/agent_loop.py` L236 | Agent Loop 抽象基类，定义多步推理循环 |
| `AgentLoopWorker` | `verl/experimental/agent_loop/agent_loop.py` L392 | Agent Loop 工作器，管理批量消息的异步处理 |
| `AgentLoopOutput` | `verl/experimental/agent_loop/agent_loop.py` L177 | Agent Loop 输出数据结构 |
| `AsyncLLMServerManager` | `verl/experimental/agent_loop/agent_loop.py` L99 | 异步 LLM 推理服务管理器，负责负载均衡和粘性会话 |
| `GlobalRequestLoadBalancer` | `verl/experimental/agent_loop/agent_loop.py` L58 | 全局请求负载均衡器（Ray remote actor） |
| `EnvLoop` | `verl/experimental/vla/env_loop.py` L30 | VLA 环境交互循环，管理模型与仿真器的流水线交互 |
