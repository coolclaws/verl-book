## 第五章 Worker 基础架构

> "分布式系统的复杂性不在于单个节点做什么，而在于如何协调成百上千个节点做正确的事。verl 的 Worker 架构正是这一协调机制的核心。"

### Single-Controller 模型

verl 采用 **Single-Controller** 编程模型：一个控制进程（Driver）编排多个 Worker 进程。控制器负责定义数据流（"先 rollout，再计算奖励，然后训练 actor"），Worker 负责执行具体计算。这与 Megatron-LM 等框架的 SPMD（所有进程执行相同代码）模型形成对比。

Single-Controller 的优势是**灵活性**——控制器代码就是普通的 Python 脚本，可以用 if/else、循环等控制流自由组合训练步骤。代价是需要一套高效的分发/收集机制来桥接控制器与 Worker。

### Worker 基类

`# 文件: verl/single_controller/base/worker.py L34-48`

Worker 的分布式身份由两个数据类描述：

```python
@dataclass
class DistRankInfo:
    tp_rank: int    # 张量并行 rank
    dp_rank: int    # 数据并行 rank
    pp_rank: int    # 流水线并行 rank
    cp_rank: int    # 上下文并行 rank

@dataclass
class DistGlobalInfo:
    tp_size: int
    dp_size: int
    pp_size: int
    cp_size: int
```

这四维并行信息覆盖了当前主流的所有并行策略，为后续的数据分发提供了依据。

`# 文件: verl/single_controller/base/worker.py L76-220`

`Worker` 类继承自 `WorkerHelper`，在 `__init__` 中完成三件事：

1. **设备配置**：处理 `CUDA_VISIBLE_DEVICES`、HIP/ROCR 等环境变量，兼容 NVIDIA GPU 和 华为 NPU
2. **通信设置**：从环境变量读取 `WORLD_SIZE`、`RANK`、`MASTER_ADDR` 等，配置分布式通信
3. **分发注册**：初始化 `__dispatch_dp_rank` 和 `__collect_dp_rank` 字典，为后续的数据分发做准备

### dispatch/collect 机制

这是 Worker 架构中最关键的设计。每个 Worker 通过 `_register_dispatch_collect_info` 注册自己在特定 mesh（如 "actor"、"rollout"）中的数据并行 rank 和是否参与收集：

`# 文件: verl/single_controller/base/worker.py L86-100`

当控制器调用一个被 `@register` 装饰的方法时，框架会：
1. **Dispatch**：根据分发模式，将数据按 `dp_rank` 分片发送到对应 Worker
2. **Execute**：Worker 执行计算
3. **Collect**：根据 `is_collect` 标记，只从需要的 Worker 收集结果

`# 文件: verl/single_controller/base/decorator.py L25-47`

`Dispatch` 枚举定义了七种分发模式：

- `ONE_TO_ALL`：控制器发送相同数据到所有 Worker（如初始化命令）
- `DP_COMPUTE_PROTO`：按数据并行维度切分 `DataProto`（最常用）
- `ALL_TO_ALL`：每个 Worker 收到完整数据
- `RANK_ZERO`：只发送到 rank 0

### ResourcePool 与 WorkerGroup

`# 文件: verl/single_controller/base/worker_group.py L27-73`

`ResourcePool` 管理跨节点的 GPU 资源。它记录每个节点上的进程数，并提供 `world_size`、`local_world_size_list`、`local_rank_list` 等计算方法。这种抽象使得 verl 可以灵活适配不同的集群拓扑——无论是单机 8 卡还是多机异构环境。

`# 文件: verl/single_controller/base/worker_group.py L123-255`

`WorkerGroup` 是 Worker 的管理容器，核心功能有三：

1. **方法绑定**（`_bind_worker_method`）：扫描 Worker 类中所有带 `@register` 装饰的方法，为每个方法生成对应的分发/收集包装函数，并绑定到 WorkerGroup 实例上
2. **存活检查**（`start_worker_aliveness_check`）：启动后台线程持续监控 Worker 健康状态，任一 Worker 死亡时发送 `SIGABRT` 信号终止训练
3. **融合 Worker 支持**（`fused_worker_used`）：允许多个角色共享同一组物理 Worker，这是 HybridEngine 的基础

### ClassWithInitArgs：延迟实例化

`# 文件: verl/single_controller/base/worker_group.py L76-99`

`ClassWithInitArgs` 将类及其构造参数封装起来，延迟到远程节点上再实例化。这是因为在 Ray 环境中，Worker 类需要在远程进程中创建，控制器只需传递"创建指令"而非实例本身。

### @register 装饰器的工作流程

当开发者编写：

```python
@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
def compute_log_probs(self, data):
    ...
```

实际发生的是：
1. `register` 在方法上附加 `MAGIC_ATTR` 属性，记录分发模式和执行模式
2. `WorkerGroup._bind_worker_method` 在运行时读取这些属性
3. 生成包装函数：先按 `dp_rank` 切分输入数据，再远程调用每个 Worker 的原始方法，最后收集结果

这种"声明式分发"的设计让 Worker 开发者只需关注单卡逻辑，分布式细节由框架处理。

### 本章小结

verl 的 Worker 架构以 Single-Controller 模型为核心，通过 `Worker` 基类管理分布式身份，通过 `@register` 装饰器声明分发策略，通过 `WorkerGroup` 实现方法绑定和生命周期管理。这套机制将分布式编排的复杂性封装在框架内部，让上层代码可以像编写单机程序一样定义训练流程。
