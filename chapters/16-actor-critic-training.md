# 第十六章 Actor-Critic 训练流程

> "PPO 算法的精髓在于 Actor 和 Critic 的协作——Actor 负责生成策略，Critic 负责评估价值。两者的训练流程看似对称，实则在实现细节上有诸多差异。"

## BasePPOActor 与 BasePPOCritic 抽象

verl 为 Actor 和 Critic 各定义了一个抽象基类，接口极其精简。

`# 文件: verl/workers/actor/base.py L27-66`

`BasePPOActor` 定义两个抽象方法：`compute_log_prob()` 计算给定数据的对数概率，`update_policy()` 执行策略更新。这种设计将"计算什么"与"如何计算"分离——基类定义语义契约，子类负责具体的分布式实现。

`# 文件: verl/workers/critic/base.py L27-41`

`BasePPOCritic` 同样定义两个方法：`compute_values()` 计算状态价值，`update_critic()` 更新价值网络。两个基类的对称性体现了 Actor-Critic 架构的本质。

| 组件 | 计算方法 | 更新方法 | 输出 |
|------|---------|---------|------|
| Actor | compute_log_prob | update_policy | log_probs, entropy |
| Critic | compute_values | update_critic | values |

## DP Actor 训练流程

`DataParallelPPOActor` 是 FSDP 数据并行的 Actor 实现，也是最常用的 Actor 类。

`# 文件: verl/workers/actor/dp_actor.py L49-98`

构造函数中的关键初始化包括：`use_remove_padding` 控制是否移除 padding 以加速计算；`ulysses_sequence_parallel_size` 支持序列并行；`compute_entropy_from_logits` 默认使用 `torch.compile` 编译以获得更好的性能。当参数精度为 `float16` 时，启用 `ShardedGradScaler` 进行混合精度训练。

`_forward_micro_batch()` 是核心前向方法。它处理两条路径：当 `use_remove_padding=True` 时，先通过 `unpad_input()` 移除 padding token，再做前向传播，最后 `pad_input()` 恢复形状；否则直接带 padding 前向。

`# 文件: verl/workers/actor/dp_actor.py L113-163`

移除 padding 的设计动机是：批次中各样本长度差异大时，padding 导致大量无效计算。通过 `flash_attn_varlen` 配合 unpad 输入，可以显著减少 FLOPs。

## Critic 价值网络训练

`DataParallelPPOCritic` 的结构与 Actor 高度对称，但有几处关键差异。

`# 文件: verl/workers/critic/dp_critic.py L42-51`

Critic 的前向方法 `_forward_micro_batch()` 输出维度不同——它取 `output.logits` 并截取 `[-response_length-1:-1]` 的位置作为 value 预测。这个偏移是因为 value 预测对应的是当前 token 位置对未来回报的估计，需要与 reward 的时间步对齐。

`# 文件: verl/workers/critic/dp_critic.py L53-132`

`update_critic()` 方法实现了标准的 PPO 价值函数更新。它将数据按 `ppo_mini_batch_size` 切分为 mini-batch，每个 mini-batch 再按 `ppo_micro_batch_size` 切分为 micro-batch 做梯度累积。

`# 文件: verl/workers/critic/dp_critic.py L192-263`

损失函数通过 `core_algos.compute_value_loss()` 计算，包含 value clipping 机制——当 value 预测偏离旧值超过 `cliprange_value` 时，使用裁剪后的损失，防止价值函数更新过猛。

## 梯度裁剪与混合精度

两个模型都实现了梯度裁剪逻辑，但实现方式根据 FSDP 版本不同而有差异。

`# 文件: verl/workers/critic/dp_critic.py L134-150`

Critic 的 `_optimizer_step()` 方法展示了三种情况：FSDP v1 调用 `model.clip_grad_norm_()`；FSDP v2 调用自定义的 `fsdp2_clip_grad_norm_()`（因为标准接口不支持 CPU 上的 DTensor）；非 FSDP 则使用 PyTorch 原生的 `clip_grad_norm_`。

当梯度范数不是有限值时，直接跳过更新并清零梯度，避免 NaN 传播。这是一个重要的数值稳定性保障。

Actor 端在 `float16` 精度下使用 `ShardedGradScaler` 进行损失缩放，通过动态调整 scale 因子来避免梯度下溢。`bfloat16` 由于其更大的动态范围，通常不需要 GradScaler。

`# 文件: verl/workers/actor/dp_actor.py L92-98`

## 本章小结

本章深入分析了 verl 的 Actor-Critic 训练实现。`BasePPOActor` 和 `BasePPOCritic` 通过精简的抽象接口定义了语义契约；`DataParallelPPOActor` 支持 remove padding、序列并行、torch.compile 等优化；`DataParallelPPOCritic` 实现了带 value clipping 的价值函数更新；梯度裁剪和混合精度机制保障了训练的数值稳定性。Actor 与 Critic 虽然结构对称，但在前向输出处理、精度策略和损失计算上各有侧重。
