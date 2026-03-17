# 第十七章 LoRA 与参数高效训练

> "当模型规模达到数百亿参数时，全参微调的成本令人望而却步。LoRA 通过低秩分解将可训练参数压缩到原来的千分之一，但与 FSDP 分布式训练的结合并非易事。" verl 在 `fsdp_utils.py` 中提供了一套完整的 LoRA 集成方案。

## LoRA 集成方式

verl 通过 HuggingFace PEFT 库集成 LoRA。在 `RayPPOTrainer` 构造函数中，系统检测 `lora_rank` 配置来判断是否启用 LoRA 模式。

`# 文件: verl/trainer/ppo/ray_trainer.py L295-298`

当 `lora_rank > 0` 或指定了 `lora_adapter_path` 时，`ref_in_actor` 被设为 `True`，这意味着参考策略可以直接复用 Actor 模型——只需禁用 LoRA 适配器即可得到原始基础模型的输出。这一设计避免了额外加载一份参考模型的显存开销。

FSDP 的 wrap policy 需要特殊处理 LoRA 模块。`get_fsdp_wrap_policy()` 函数在 `is_lora=True` 时添加 lambda 策略，确保每个有可训练权重的叶子模块被独立包装。

`# 文件: verl/utils/fsdp_utils.py L76-143`

这个 lambda 策略的判断条件是：模块无子模块（叶子节点）、拥有 `weight` 属性、且 `weight.requires_grad` 为 `True`。这精确地匹配了 LoRA 的 A/B 矩阵模块，使 FSDP 能正确分片这些小参数。

## collect_lora_params 参数提取

将训练好的 LoRA 参数同步到推理引擎是一个核心挑战。`collect_lora_params()` 函数负责从 FSDP 分片模型中提取 LoRA 参数。

`# 文件: verl/utils/fsdp_utils.py L633-688`

该函数支持两种模式：

| 模式 | 条件 | 行为 |
|------|------|------|
| layered_summon | base_sync_done=True | 逐层聚合，显存友好 |
| full_summon | base_sync_done=True | 一次性聚合全部 LoRA 参数 |
| full_sync | base_sync_done=False | 聚合全部参数（含基础模型） |

`layered_summon` 是推荐模式。`layered_summon_lora_params()` 按前缀列表遍历模块树，对每个 FSDP 分片子模块调用 `FSDP.summon_full_params()` 聚合参数，然后通过 `get_peft_model_state_dict()` 提取 LoRA 部分。处理完一层后立即释放全参，避免显存峰值。

`# 文件: verl/utils/fsdp_utils.py L591-630`

## FSDP + LoRA 合并与拆分

推理时需要将 LoRA 权重合并到基础模型中。`fsdp_merge_unmerge()` 函数处理这一逻辑，并区分 FSDP v1 和 v2。

`# 文件: verl/utils/fsdp_utils.py L808-831`

FSDP v1 使用 `summon_full_params` 聚合全部参数后执行 merge；FSDP v2 则逐层聚合再 merge，显著降低显存压力。

`merged_lora_context` 上下文管理器是推荐的使用方式——进入时 merge LoRA，执行推理或权重同步，退出时自动恢复。

`# 文件: verl/utils/fsdp_utils.py L880-913`

`backup_adapters=True` 选项会在 merge 前备份基础模型权重到 CPU，退出时从备份恢复。这比直接 unmerge 更稳定，因为浮点运算的 merge + unmerge 可能引入微小的数值误差积累。

## 与全参训练对比

`normalize_peft_param_name()` 函数处理 PEFT 参数名称到标准 HuggingFace 名称的转换，确保保存的 checkpoint 格式统一。

`# 文件: verl/utils/fsdp_utils.py L753-773`

该函数移除 `base_model.model.` 和 `.base_layer` 前缀，并过滤掉 `lora_A`、`lora_B` 等适配器参数。这使得 LoRA 训练后保存的权重可以直接被标准推理框架加载。

`replace_lora_wrapper()` 则处理反向转换——当 vLLM 需要加载含 LoRA 包装的权重时，将标准参数名映射回 `base_layer.weight` 形式。

`# 文件: verl/utils/fsdp_utils.py L691-716`

## 本章小结

本章详细分析了 verl 的 LoRA 参数高效训练集成。通过 PEFT 库实现 LoRA 注入，`ref_in_actor` 机制避免了参考模型的额外显存开销；`collect_lora_params` 支持逐层和全量两种参数提取模式；`fsdp_merge_unmerge` 和 `merged_lora_context` 提供了安全的合并/拆分机制；参数名称转换函数确保了 checkpoint 格式的通用性。这套设计使 LoRA 训练在 FSDP 分布式环境下既高效又可靠。
