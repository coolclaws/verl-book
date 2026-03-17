## 第九章：Megatron 后端实现

> "当模型大到单卡放不下时，张量并行与流水线并行不再是锦上添花，而是必由之路。Megatron 后端正是 verl 为超大模型训练提供的工业级解决方案。"

### MegatronWorker 基类

`MegatronWorker` 继承自 `Worker`，是所有 Megatron 后端角色的根基类。它的核心职责是完成从 HuggingFace 配置到 Megatron Core 配置的桥接转换。这一转换看似简单，实际上涉及到词表大小对齐、精度类型映射、特殊 token 注入等诸多细节。

`# 文件: verl/workers/megatron_workers.py L106-238`

基类中最重要的方法 `_init_hf_config_and_tf_config` 执行以下关键步骤：

1. **Tokenizer 初始化**——首先将远程模型路径通过 `copy_to_local` 拷贝到本地文件系统，然后加载 tokenizer 和 processor。这一步还支持自定义聊天模板的注入，方便用户覆盖默认的对话格式。
2. **HF 配置加载与覆盖**——通过 `AutoConfig.from_pretrained` 获取原始模型配置，再用 `override_config_kwargs` 注入 bos、eos、pad 等特殊 token 的 ID。用户还可以通过 `model_config` 字段传入额外的覆盖参数。
3. **Megatron TransformerConfig 生成**——根据是否启用 mbridge 框架，走两条截然不同的路径。启用 mbridge 时，通过 `AutoBridge.from_config` 自动完成配置映射；未启用时则调用 `hf_to_mcore_config` 手动转换。mbridge 路径还进一步细分为 vanilla 模式和 provider 模式，后者支持更精细的分布式参数注入。
4. **PEFT 配置构建**——若配置中指定了 LoRA 等参数高效微调方案，则在此处提前准备好 `peft_cls`，以便后续模型构建时自动注入适配层。

为什么要在基类中统一做配置转换？根本原因在于 Actor、Ref、Critic 三个角色都需要将 HuggingFace 格式的权重映射到 Megatron 的并行分片格式上，统一的转换逻辑能避免三处代码各自维护一套映射关系，减少出错概率。

### ActorRolloutRefWorker 的混合角色设计

`ActorRolloutRefWorker` 是 Megatron 后端中最核心也最复杂的 Worker 实现。它通过一个字符串类型的 `role` 参数灵活承担 Actor、Rollout、Ref 三种角色的任意组合。

`# 文件: verl/workers/megatron_workers.py L248-266`

框架用三个布尔标志位来判断当前实例需要扮演哪些角色：当 `role` 为 `"actor_rollout_ref"` 时，三个标志位同时为真。这种设计的核心优势在于三个角色可以共享同一个进程和 GPU 显存，避免了跨进程权重传输的巨大开销。在协同定位模式下，Actor 训练完成后只需切换模式即可直接复用权重进行 Rollout 推理，无需任何数据搬运。

在初始化过程中，如果当前进程既要充当 Actor 又要充当 Rollout，框架会先用 Megatron 的并行策略初始化分布式环境（用于训练），然后再为推理引擎构建独立的 device mesh（用于 Rollout）。这两套并行拓扑可以完全不同——例如训练时用 4 路张量并行，推理时用 8 路张量并行以获得更快的生成速度。

`# 文件: verl/workers/megatron_workers.py L508-541`

### 张量并行与流水线并行集成

并行策略的初始化发生在构造函数中，通过 Megatron Core 的 `parallel_state` 模块一次性完成。框架在 `mpu.initialize_model_parallel` 调用中配置了五种并行维度：

`# 文件: verl/workers/megatron_workers.py L284-294`

| 并行维度 | 配置键 | 作用 |
|---------|-------|------|
| 张量并行（TP） | `tensor_model_parallel_size` | 切分注意力头和前馈网络 |
| 流水线并行（PP） | `pipeline_model_parallel_size` | 按层切分为多个阶段 |
| 虚拟流水线（VPP） | `virtual_pipeline_model_parallel_size` | 交错调度减少气泡 |
| 上下文并行（CP） | `context_parallel_size` | 沿序列维度切分 |
| 专家并行（EP） | `expert_model_parallel_size` | MoE 架构的专家分片 |

模型的实际构建通过 `megatron_utils.py` 中的 `get_model` 函数完成。该函数会根据当前 rank 在流水线中的位置自动判断是否需要嵌入层（`pre_process`）和输出层（`post_process`），确保只有第一个 stage 持有嵌入层、最后一个 stage 持有输出层。

`# 文件: verl/utils/megatron_utils.py L56-131`

当虚拟流水线并行启用时，每个物理 rank 会持有多个不连续的模型层组（chunk），通过交错调度来减少流水线气泡率。这也解释了为什么 `get_model` 返回的是模型列表而非单个模型对象——每个列表元素对应一个虚拟 stage 的模型 chunk。

### 权重加载与检查点管理

模型权重的加载是 Megatron 后端另一个复杂但必须解决的问题。由于 Megatron 使用并行分片格式存储权重，而大多数预训练模型以 HuggingFace 格式发布，框架需要在加载时完成格式转换。

`# 文件: verl/workers/megatron_workers.py L423-441`

框架支持三种权重加载路径：使用 mbridge 的自动转换、使用分布式检查点的直接加载、以及传统的逐层权重映射方式。在初始化结束后，Actor 角色还会创建 `MegatronCheckpointManager` 实例来管理训练过程中的检查点保存与恢复，确保长时间训练的容错能力。

### 与 FSDP 后端对比

| 对比维度 | FSDP 后端 | Megatron 后端 |
|---------|----------|--------------|
| 并行策略 | 数据并行加 ZeRO 分片 | TP 加 PP 加 DP 加 CP 加 EP |
| 模型构建 | 直接加载 HuggingFace 模型 | 需要配置转换和权重映射 |
| 适用规模 | 中等规模模型 | 超大规模模型 |
| 配置复杂度 | 较低 | 较高 |
| 通信模式 | AllGather 和 ReduceScatter | 点对点通信加 AllReduce |

Megatron 后端虽然配置复杂度更高，但其流水线并行能力使其可以训练单个节点都无法容纳的超大模型。而 FSDP 后端胜在开箱即用的简洁性，对于数据并行即可解决的中等规模场景是更务实的选择。两者并非替代关系，而是针对不同规模需求的互补方案。

### 本章小结

本章深入分析了 verl 的 Megatron 后端实现。`MegatronWorker` 基类承担了 HuggingFace 到 Megatron 的配置桥接职责，`ActorRolloutRefWorker` 通过角色标志位实现了多角色在同一进程内的高效复用，并在初始化阶段配置了包括张量并行、流水线并行、上下文并行在内的完整五维并行策略。与 FSDP 后端相比，Megatron 后端以更高的工程复杂度换取了对超大规模模型的原生支持。
