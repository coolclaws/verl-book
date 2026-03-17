# 第十九章 性能优化技巧

> "在大规模 LLM 训练中，每一个百分点的效率提升都意味着数千美元的成本节约。" verl 在序列长度均衡、分桶权重传输、CPU offload、梯度 checkpoint 和移除 padding 等方面实施了系统化的性能优化。

## 序列长度均衡

数据并行训练中，各 rank 的计算量应尽量均衡，否则快的 rank 需要等待慢的 rank，导致 GPU 空闲。由于 Transformer 的注意力计算复杂度与序列长度的平方成正比，不同长度的样本会导致严重的负载不均。

verl 通过 Karmarkar-Karp 算法解决这一问题。首先，`calculate_workload()` 估算每条样本的计算负载：

`# 文件: verl/utils/seqlen_balancing.py L27-46`

公式 `workload = 24576 * seqlen + seqlen^2` 近似了 Transformer 的 FLOPs。线性项对应 FFN 计算，二次项对应注意力计算。常数 24576 是按 7B 模型（hidden_size=4096）校准的。

`get_seqlen_balanced_partitions()` 调用 Karmarkar-Karp 差分法将样本分配到 k 个分区：

`# 文件: verl/utils/seqlen_balancing.py L49-172`

| 算法 | 复杂度 | 均衡性 | 适用场景 |
|------|--------|--------|---------|
| Karmarkar-Karp | O(n log n) | 近似最优 | 默认方案 |
| Greedy | O(n * k) | 一般 | 简单场景 |

Karmarkar-Karp 算法通过反复合并"差距最大"的两组来最小化分区间的负载差异。`equal_size=True` 确保每个分区的样本数相等，这是 DP 训练的基本要求。

在 `RayPPOTrainer._balance_batch()` 中，均衡后的分区内还会做二次排序——将较小的 micro-batch 放在两端，较大的放中间，以减少流水线并行中的气泡。

`# 文件: verl/trainer/ppo/ray_trainer.py L1018-1086`

## 分桶权重传输

训练结束后将权重同步到推理引擎时，一次性传输全部参数会造成巨大的显存峰值。`BucketedWeightSender` 将参数打包到固定大小的缓冲区中分批传输。

`# 文件: verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py L73-100`

默认缓冲区为 512 MB。发送端将参数按顺序复制到缓冲区，满一桶后通过 ZMQ IPC 管道发送元数据，接收端通过 CUDA IPC handle 直接访问 GPU 内存中的数据，实现零拷贝传输。

对于不支持 CUDA IPC 的设备，系统自动回退到 `shared_memory` 方案——通过 POSIX 共享内存段传输数据。虽然多了一次 CPU 拷贝，但避免了跨进程的网络开销。

## CPU Offload 策略

verl 实现了多层次的 CPU offload，在训练和推理交替的场景中释放 GPU 显存给对方。

模型 offload 通过 `offload_fsdp_model_to_cpu()` 和 `load_fsdp_model_to_gpu()` 实现：

`# 文件: verl/utils/fsdp_utils.py L146-203`

FSDP v1 通过操作 `flat_param` 的底层存储直接移动数据；FSDP v2 则简单调用 `model.cpu()` / `model.to(device)`。两种版本都在 offload 后调用 `empty_cache()` 释放 GPU 缓存。

优化器状态的 offload 同样重要——Adam 优化器为每个参数维护两个动量缓冲区，显存占用是参数本身的两倍。

`# 文件: verl/utils/fsdp_utils.py L206-227`

`offload_fsdp_optimizer()` 遍历所有参数组，将 state 中的 Tensor 逐个移到 CPU；`load_fsdp_optimizer()` 执行反向操作。两者都使用 `non_blocking=True` 实现异步传输。

激活值 offload 通过 `CpuOffloadHookWithOffloadHandler` 实现，利用 PyTorch 的 saved tensor hook 机制，在前向传播时自动将中间激活值移至 CPU，反向传播时再取回。

`# 文件: verl/utils/activation_offload.py L54-79`

## 梯度 Checkpoint

梯度 checkpoint（又称激活重计算）是 verl 支持的另一项关键优化。通过在配置中设置 `gradient_checkpointing: true`，系统在前向传播时不保存中间层的激活值，而是在反向传播时重新计算。这以约 33% 的额外计算换取了大幅的显存节省，使得更大的 batch size 成为可能。

verl 在 FSDP worker 初始化时根据配置自动启用梯度 checkpoint，利用 HuggingFace Transformers 提供的 `gradient_checkpointing_enable()` 接口。

## 移除 Padding 优化

Padding 是变长序列批处理的常规做法，但它带来了大量无效计算。verl 的 `use_remove_padding` 优化将批次中所有有效 token 拼接为一条长序列，配合 FlashAttention 的 `varlen` 接口处理。

`# 文件: verl/workers/actor/dp_actor.py L164-200`

具体流程为：`unpad_input()` 根据 `attention_mask` 提取有效 token 及其索引；前向传播在紧凑序列上执行；`pad_input()` 将输出恢复到原始形状。当批次中长短序列差异大时（例如最长 2048、最短 128），移除 padding 可以减少约 50% 的计算量。

动态 batch 机制（`use_dynamic_bsz`）进一步优化：`prepare_dynamic_batch()` 根据 `max_token_len` 将一个大 batch 动态拆分为多个不等大小的 micro-batch，确保每个 micro-batch 的总 token 数不超过限制。

`# 文件: verl/utils/seqlen_balancing.py L489-525`

## 本章小结

本章系统梳理了 verl 的性能优化技巧。Karmarkar-Karp 序列长度均衡算法将 DP rank 间的负载差异最小化；分桶权重传输通过 ZMQ IPC 管道实现低延迟、低显存峰值的参数同步；多层次 CPU offload 策略在训练/推理交替时动态管理显存；梯度 checkpoint 以计算换空间；移除 padding 和动态 batch 减少无效计算。这些优化相互协作，共同支撑了 verl 在大规模 LLM 强化学习训练中的高效表现。
