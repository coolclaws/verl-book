## 第八章 FSDP 后端实现

> "FSDP 将模型参数分片到多个 GPU 上，每个 GPU 只持有参数的一个切片。这既是显存优化的利器，也是工程实现的挑战。"

### FSDP 在 verl 中的角色

FSDP（Fully Sharded Data Parallel）是 verl 默认的训练后端。与 Megatron-LM 的张量并行不同，FSDP 通过**参数分片**实现显存优化：每个 GPU 只存储模型参数的 1/N，前向/反向时按需通过 AllGather 收集完整参数，计算后立即释放。verl 同时支持 FSDP（v1）和 FSDP2（基于 `fully_shard` API）。

### Device Mesh 配置

`# 文件: verl/workers/fsdp_workers.py L101-108`

```python
def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh(device_name,
            mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh(device_name,
            mesh_shape=(world_size // fsdp_size, fsdp_size),
            mesh_dim_names=["ddp", "fsdp"])
    return device_mesh
```

当 `fsdp_size=-1` 时，所有 GPU 构成一个 FSDP 组（纯 ZeRO-3）；当 `fsdp_size` 小于 `world_size` 时，形成 HSDP（Hybrid Sharded Data Parallel）——外层 DDP 复制，内层 FSDP 分片。HSDP 减少了跨节点通信，适合多节点大规模训练。

`# 文件: verl/workers/fsdp_workers.py L174`

Worker 初始化时根据配置的 `fsdp_size` 创建 mesh：

```python
self.device_mesh = create_device_mesh(
    world_size=world_size,
    fsdp_size=self.config.actor.fsdp_config.fsdp_size
)
```

### FSDP Wrapping 策略

`# 文件: verl/utils/fsdp_utils.py L76-143`

`get_fsdp_wrap_policy` 函数决定了哪些子模块被独立包装为 FSDP 单元。verl 支持两种策略：

1. **Transformer 层级包装**：基于 `_no_split_modules` 属性（HuggingFace 模型自带），将每个 Transformer Layer 包装为独立的 FSDP 单元
2. **参数数量包装**：基于 `min_num_params` 阈值，超过阈值的子模块被独立包装

LoRA 场景下，额外添加了 **Lambda 策略**——将所有叶子模块中 `weight.requires_grad=True` 的模块独立包装，确保 LoRA 参数的梯度计算正确。

### FSDP2 实现

`# 文件: verl/utils/fsdp_utils.py L534-559`

FSDP2 使用 `fully_shard` API，其包装逻辑更为精细：

```python
def apply_fsdp2(model, fsdp_kwargs, config):
    modules = _select_fsdp2_wrap_targets(model, fsdp_transformer_layer_cls_to_wrap)
    for module in modules:
        fully_shard(module, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)  # 根模块最后包装
```

`_select_fsdp2_wrap_targets` 选择包装目标时考虑了 `tie_word_embeddings` 的情况——当输入嵌入和输出头共享权重时，两者不能独立包装，否则会导致分片冲突。

`# 文件: verl/utils/fsdp_utils.py L510-531`

### 参数 offload/load 机制

verl 实现了两套 offload 函数，分别对应 FSDP v1 和 v2：

`# 文件: verl/utils/fsdp_utils.py L146-204`

**FSDP v1 offload** 直接操作 `FlatParameter` 的底层存储：

```python
def offload_fsdp_model_to_cpu(model):
    for handle in model._all_handles:
        flat_param = handle.flat_param
        handle.flat_param_to(torch.device("cpu"), non_blocking=True)
        flat_param._local_shard = flat_param.data
```

**FSDP2 offload** 则简单得多，因为 FSDP2 的参数就是标准的 `DTensor`：

```python
def offload_fsdp2_model_to_cpu(model, empty_cache=True):
    model.cpu()
    if empty_cache:
        get_torch_device().empty_cache()
```

`fsdp_version` 函数统一了版本检测逻辑：

`# 文件: verl/utils/fsdp_utils.py L402-408`

```python
def fsdp_version(model):
    if isinstance(model, FSDP): return 1
    elif isinstance(model, FSDPModule): return 2
    else: return 0
```

### 优化器 offload

`# 文件: verl/utils/fsdp_utils.py L206-227`

优化器 offload 遍历所有参数组，将每个状态张量搬到 CPU：

```python
def offload_fsdp_optimizer(optimizer):
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)
```

这里使用 `non_blocking=True` 实现异步传输——CPU 搬运与后续的 GPU 计算可以重叠，减少态切换的延迟。

### 模型构建流程

`# 文件: verl/workers/fsdp_workers.py L329-684`

`_build_model_optimizer` 是 ActorRolloutRefWorker 中最长的方法，完成以下步骤：

1. **加载 HuggingFace 模型**：使用 `AutoModelForCausalLM.from_pretrained`，支持 VL 模型自动检测
2. **应用 Monkey Patch**：注入 remove_padding、Ulysses SP、融合算子等优化
3. **LoRA 配置**：支持从预训练 adapter 加载或从配置新建
4. **FSDP 包装**：根据 `strategy` 字段选择 FSDP v1 或 v2 路径
5. **优化器与学习率调度器**：支持 cosine 和 constant-with-warmup 两种调度策略

FSDP v2 路径的特殊之处在于需要先保存完整状态字典，包装后再通过 `fsdp2_load_full_state_dict` 广播加载：

`# 文件: verl/workers/fsdp_workers.py L634-637`

```python
full_state = actor_module.state_dict()
apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
```

### 智能分片放置

`# 文件: verl/utils/fsdp_utils.py L562-572`

`get_shard_placement_fn` 选择能被 `fsdp_size` 整除的维度进行分片，避免不必要的 padding：

```python
def shard_placement_fn(param):
    for i in range(len(param.shape)):
        if param.shape[i] % fsdp_size == 0:
            return Shard(i)
    return Shard(0)  # 回退到第一维
```

### 本章小结

verl 的 FSDP 后端同时支持 v1 和 v2 两个版本，通过 `fsdp_version` 函数统一分流。Device Mesh 配置支持纯 FSDP 和 HSDP 两种拓扑。参数和优化器的 offload/load 机制是 HybridEngine 态切换的基础，异步传输减少了切换开销。FSDP2 路径利用 `fully_shard` API 和 `DTensor` 实现了更简洁的参数管理，是 verl 未来的演进方向。
