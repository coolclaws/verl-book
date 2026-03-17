# 第十四章 Ray 分布式编排

> "分布式系统的核心挑战不是计算本身，而是如何让多个异构组件像交响乐团一样协调运作。" verl 选择 Ray 作为编排层，用 Single Controller 模式将复杂的多角色调度化繁为简。

## RayPPOTrainer 主训练循环

`RayPPOTrainer` 是 verl 的分布式训练核心，运行在 driver 进程上，通过 RPC 调用远程 Worker 完成全部计算。其设计哲学是"轻量调度、远程执行"——driver 只负责数据流编排和优势函数等轻量计算，重型的模型推理与训练全部下发给 Worker。

`# 文件: verl/trainer/ppo/ray_trainer.py L225-242`

构造函数接收四个关键参数：`role_worker_mapping` 将角色映射到 Worker 类，`resource_pool_manager` 管理 GPU 资源池，`ray_worker_group_cls` 指定 Worker 组的实现类，以及 `config` 配置对象。

`fit()` 方法是训练主循环的入口。它首先加载 checkpoint 并将权重同步至推理引擎，然后进入 epoch 迭代。每个 step 的数据流按固定顺序执行：生成 rollout、计算 ref log prob、计算 values、提取 reward、计算 advantage、更新 Actor、更新 Critic。

`# 文件: verl/trainer/ppo/ray_trainer.py L1230-1300`

这种"单控制器"设计的优势在于数据流清晰可见——所有步骤的编排逻辑集中在一个文件中，而非分散在各个 Worker 内部。

## Role-Worker 映射机制

verl 用 `Role` 枚举定义训练中的角色，`WorkerType` 定义对应的 Worker 实现。`TaskRunner` 类负责建立两者的映射。

`# 文件: verl/trainer/main_ppo.py L108-178`

`TaskRunner.run()` 按顺序添加各角色的 Worker：

| 角色 | Worker 类 | 说明 |
|------|-----------|------|
| ActorRollout | AsyncActorRolloutRefWorker | Actor 与 Rollout 合并 |
| Critic | CriticWorker | 独立 Critic 模型 |
| RefPolicy | 复用 Actor 类 | LoRA 时与 Actor 共享 |
| RewardModel | 按需注册 | 可独立资源池 |

映射完成后，所有共享同一资源池的角色通过 `create_colocated_worker_cls` 合并为一个联合 Worker 类，这使得多个模型可以共享 GPU 而无需进程间通信。

`# 文件: verl/trainer/ppo/ray_trainer.py L765-775`

## ResourcePoolManager 资源池管理

`ResourcePoolManager` 是 GPU 资源的抽象层。它将物理 GPU 组织为命名资源池，每个池包含若干 Ray PlacementGroup。

`# 文件: verl/single_controller/ray/base.py L182-213`

资源池规格由 `resource_pool_spec` 定义，例如 `{"global_pool": [8, 8]}` 表示两个节点各 8 张 GPU。`mapping` 字典将角色映射到资源池名称。这种间接映射的好处是：不同角色可以灵活地共享或隔离 GPU 资源，只需修改 mapping 即可。

`RayResourcePool` 在创建 PlacementGroup 时使用 `STRICT_PACK` 策略，确保同一节点上的 GPU 被打包在一起。排序函数 `sort_placement_group_by_node_ip` 保证多次运行时 RANK 分配的一致性，这对 checkpoint 恢复至关重要。

`# 文件: verl/single_controller/ray/base.py L69-86`

## Ray 集群初始化

`main_ppo.py` 中的 `run_ppo()` 函数负责初始化 Ray 集群。它合并默认与用户自定义的 `runtime_env`，设置 NCCL 调试、tokenizer 并行等环境变量。

`# 文件: verl/trainer/main_ppo.py L49-99`

值得注意的是，`TaskRunner` 被包装为 `ray.remote(num_cpus=1)` Actor 在 worker 节点上运行，而非在 head 节点上。这是因为 head 节点资源有限，将 driver 调度到 worker 节点可以避免资源争抢。最终通过 `ray.get(runner.run.remote(config))` 阻塞等待训练完成。

## 本章小结

本章剖析了 verl 的 Ray 分布式编排架构。`RayPPOTrainer` 以 Single Controller 模式在 driver 进程上编排整个 PPO 数据流；`Role-Worker` 映射机制将逻辑角色与物理实现解耦；`ResourcePoolManager` 通过 PlacementGroup 管理 GPU 资源池；`run_ppo()` 完成 Ray 集群初始化。这套设计使得 verl 在保持代码可读性的同时，实现了灵活的多角色分布式训练。
