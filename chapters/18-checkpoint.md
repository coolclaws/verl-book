# 第十八章 Checkpoint 与容错恢复

> "分布式训练中，任何节点的故障都可能导致数小时的计算付之东流。Checkpoint 机制是训练可靠性的最后防线。" verl 针对 FSDP 和 Megatron 两种并行后端分别实现了 checkpoint 管理器。

## BaseCheckpointManager 基类

`BaseCheckpointManager` 定义了 checkpoint 管理的统一接口，采用 SPMD（Single Program Multiple Data）模式——每个 rank 独立保存自己的分片数据。

`# 文件: verl/utils/checkpoint/checkpoint_manager.py L29-127`

基类管理四类状态：model（模型参数）、optimizer（优化器状态）、lr_scheduler（学习率调度器）、extra（RNG 状态等附加信息）。`checkpoint_load_contents` 和 `checkpoint_save_contents` 列表控制哪些内容需要保存/加载，默认全部包含。

这种细粒度控制的设计动机是：有时用户只想从 checkpoint 加载模型权重而不恢复优化器状态（例如从预训练模型开始新的 RL 训练），或者只保存模型用于评估而跳过优化器以节省存储。

容量管理通过 `ensure_checkpoint_capacity()` 实现，支持 `max_ckpt_to_keep` 参数自动清理旧的 checkpoint 目录。

## FSDP Checkpoint Manager

`FSDPCheckpointManager` 是 FSDP 后端的 checkpoint 实现，每个 rank 保存自己的分片状态。

`# 文件: verl/utils/checkpoint/fsdp_checkpoint_manager.py L57-100`

保存时，每个 rank 生成三个文件：

| 文件 | 内容 | 命名格式 |
|------|------|---------|
| model shard | 模型参数分片 | model_world_size_{N}_rank_{R}.pt |
| optim shard | 优化器状态分片 | optim_world_size_{N}_rank_{R}.pt |
| extra state | LR scheduler + RNG | extra_state_world_size_{N}_rank_{R}.pt |

`# 文件: verl/utils/checkpoint/fsdp_checkpoint_manager.py L184-249`

保存过程使用 `ShardedStateDictConfig` 和 `ShardedOptimStateDictConfig`，开启 `offload_to_cpu=True` 以减少 GPU 显存压力。Rank 0 额外保存 HuggingFace tokenizer、model config 和 FSDP 配置元数据。

加载时，每个 rank 下载并加载自己对应的分片文件。RNG 状态的恢复确保了训练的可复现性。最后通过 `torch.distributed.barrier()` 同步所有 rank。

`# 文件: verl/utils/checkpoint/fsdp_checkpoint_manager.py L102-182`

如果配置了 `should_save_hf_model`，系统还会在 rank 0 上聚合全量模型权重并以 HuggingFace 格式保存到 `huggingface/` 子目录，方便后续直接用于推理。

## Megatron Checkpoint Manager

`MegatronCheckpointManager` 处理 Megatron-LM 的分布式 checkpoint，复杂度更高——需要协调张量并行（TP）、流水线并行（PP）和数据并行（DP）三个维度。

`# 文件: verl/utils/checkpoint/megatron_checkpoint_manager.py L57-150`

它使用 Megatron 的 `dist_checkpointing` 模块进行分布式保存/加载。每个 PP stage 只持有部分模型层，保存时需要正确处理跨 stage 的参数映射。加载时通过 `load_dist_checkpointing` 自动处理 TP/PP 维度的参数重分片。

## 断点续训机制

`RayPPOTrainer` 的 `_load_checkpoint()` 方法实现了完整的断点续训流程。

`# 文件: verl/trainer/ppo/ray_trainer.py L923-978`

系统支持三种恢复模式：`disable` 从头训练；`auto` 自动寻找最新 checkpoint；`resume_path` 从指定路径恢复。`find_latest_ckpt_path()` 通过扫描 `latest_checkpointed_iteration.txt` 文件找到最新的有效 checkpoint。

恢复过程分四步：加载 Actor checkpoint、加载 Critic checkpoint、加载 DataLoader 状态（保证数据顺序一致）、设置 `global_steps`。DataLoader 状态的恢复依赖 `StatefulDataLoader`，它记录了 sampler 的随机状态和当前迭代位置。

保存 checkpoint 时，系统通过 `latest_checkpointed_iteration.txt` 实现原子性标记——只有全部分片文件写入成功后才更新这个标记文件。异步保存模式（`async_save=True`）下跳过写入标记，等异步操作完成后再写入。

`# 文件: verl/trainer/ppo/ray_trainer.py L854-921`

## 本章小结

本章分析了 verl 的 checkpoint 与容错恢复体系。`BaseCheckpointManager` 提供细粒度的保存/加载控制；`FSDPCheckpointManager` 以 SPMD 方式管理分片状态，支持 HuggingFace 格式导出；`MegatronCheckpointManager` 处理多维并行的复杂场景；断点续训机制通过 DataLoader 状态恢复和原子性标记确保训练的连续性。这套设计在容错性和灵活性之间取得了良好的平衡。
