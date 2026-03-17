## 第七章 HybridEngine 设计理念

> "在 RL 训练中，一块 GPU 既要训练又要推理。如何让两个截然不同的工作负载高效共享同一片显存，是 verl 最核心的技术挑战。"

### 问题背景：GPU 显存困局

LLM 的 RL 训练需要同时运行多个模型角色：

- **Actor**：策略模型，需要前向+反向传播，占用模型参数+优化器状态+梯度+激活
- **Rollout**：推理引擎，需要自回归生成，占用模型参数+KV Cache
- **Reference**：参考策略，需要前向推理，占用模型参数

如果为每个角色分配独立的 GPU，一个 7B 模型就需要 3 倍的 GPU 资源。更关键的是，这三个角色**不会同时活跃**——训练 Actor 时 Rollout 闲置，推理生成时 Actor 的优化器状态无人使用。

### 3D-HybridEngine 概念

verl 的解决方案是将 Actor、Rollout、Reference 三个角色**融合在同一组 GPU 上**，通过时分复用来切换角色。这就是 3D-HybridEngine 的核心思想——"3D"指三个角色维度。

`# 文件: verl/trainer/ppo/ray_trainer.py L272-278`

```python
self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
assert self.hybrid_engine, "Currently, only support hybrid engine"

if self.hybrid_engine:
    assert Role.ActorRollout in role_worker_mapping or \
           Role.ActorRolloutRef in role_worker_mapping
```

控制器层面通过 `Role.ActorRolloutRef` 将三个角色映射到同一个 Worker 类。这意味着同一个 `ActorRolloutRefWorker` 实例在不同时刻扮演不同角色。

### ActorRolloutRefWorker：三角色融合

`# 文件: verl/workers/fsdp_workers.py L143-203`

```python
class ActorRolloutRefWorker(Worker, DistProfilerExtension):
    def __init__(self, config, role, **kwargs):
        ...
        self.role = role
        assert self.role in ["actor", "rollout", "ref",
                             "actor_rollout", "actor_rollout_ref"]

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]
```

`role` 参数决定了该 Worker 实际承担哪些角色。当 `role="actor_rollout_ref"` 时，三个布尔标志都为 `True`，Worker 会同时初始化训练引擎（FSDP 包装的模型+优化器）和推理引擎（vLLM/SGLang）。

### 内存复用策略

HybridEngine 的显存管理分为三个阶段：

**训练态**（Actor 活跃）：
- GPU 上：模型参数 + 优化器状态 + 梯度 + 激活
- 推理引擎处于 sleep 状态，KV Cache 已释放

**推理态**（Rollout 活跃）：
- GPU 上：模型参数 + KV Cache
- 优化器状态和梯度已卸载到 CPU

**参考态**（Reference 活跃）：
- 如果使用 LoRA：禁用 adapter 后的同一模型就是 Reference
- 如果不使用 LoRA：模型参数 offload 到 CPU 后由 FSDP CPUOffload 管理

`# 文件: verl/workers/fsdp_workers.py L238-245`

```python
self._is_offload_param = False
self._is_offload_optimizer = False
if self._is_actor:
    self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
    self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)
elif self._is_ref:
    self._is_offload_param = self.config.ref.fsdp_config.get("param_offload", False)
```

### 态切换流程：rollout_mode

`# 文件: verl/workers/fsdp_workers.py L750-855`

`rollout_mode` 方法是训练态→推理态的关键切换路径：

1. **加载模型到 GPU**：如果模型已 offload 到 CPU，先搬回 GPU
2. **提取参数**：从 FSDP 模型中获取完整参数字典（处理 LoRA、DTensor 等情况）
3. **卸载模型到 CPU**：训练模型参数搬到 CPU，为推理引擎腾出显存
4. **唤醒推理引擎**：恢复 vLLM/SGLang 的权重和 KV Cache
5. **同步权重**：将训练模型的最新参数推送到推理引擎

LoRA 场景下的处理尤为巧妙——通过 `collect_lora_params` 只提取 LoRA 权重差量，而非完整模型参数，大幅减少了传输开销。

### 为什么选择时分复用

替代方案是**空间分隔**——Actor 和 Rollout 分别占用不同的 GPU 组。verl 选择时分复用的原因：

1. **显存效率**：一个 70B 模型在 BF16 下占 140GB 显存。空间分隔意味着 Actor 和 Rollout 各需 140GB，总计 280GB；时分复用只需 140GB + 优化器 offload 开销
2. **无跨节点参数传输**：空间分隔方案中，训练完成后需要将更新的参数从 Actor GPU 传输到 Rollout GPU，这在多节点场景下是巨大的通信瓶颈
3. **弹性扩展**：时分复用方案下，增加 GPU 可以同时加速训练和推理，而非只加速其中一个

当然，时分复用的代价是**态切换开销**——每次切换需要 offload/load 参数、重建 KV Cache。verl 通过异步 offload、sleep/resume 机制等优化将这一开销降至可接受范围。

### LoRA 场景的特殊优化

`# 文件: verl/workers/fsdp_workers.py L199-203`

```python
self._is_lora = self.config.model.get("lora_adapter_path") is not None or self._lora_rank > 0
```

当使用 LoRA 微调时，HybridEngine 获得额外优势：

- **Reference 零成本**：禁用 LoRA adapter 后的模型就是原始参考策略，无需额外内存
- **权重同步高效**：只需同步 LoRA 权重（通常只有完整模型的 0.1%-1%）
- **训练内存更小**：只有 LoRA 参数需要优化器状态和梯度

### 本章小结

3D-HybridEngine 是 verl 的核心创新，通过将 Actor/Rollout/Reference 三角色融合在同一组 GPU 上，以时分复用替代空间分隔，大幅提升了 GPU 显存利用率。`ActorRolloutRefWorker` 通过 role 标志管理多角色身份，通过 offload/load 和 sleep/resume 机制实现态切换。LoRA 场景下，这一设计的优势更为突出。
