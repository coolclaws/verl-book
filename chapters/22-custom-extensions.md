## 第二十二章 自定义扩展指南

> "框架的价值不在于它内置了多少功能，而在于它让用户扩展新功能有多容易。verl 通过统一的注册表模式，让自定义扩展变得优雅而一致。"

### 22.1 注册表模式统一扩展

verl 在核心算法层采用了统一的注册表模式（Registry Pattern）：每个可扩展组件维护一个全局字典，通过装饰器将用户实现注册到字典中，运行时按名称查找。这种模式贯穿优势估计器、策略损失函数、训练引擎和 Agent Loop 四大扩展点。

注册表模式的设计哲学是"开放-封闭原则"——框架对扩展开放，对修改封闭。用户无需改动任何框架源码，只需在自己的文件中使用装饰器即可注入新功能。

为什么不使用类继承或插件系统？注册表模式比类继承更轻量——优势估计器和策略损失本质上是纯函数，不需要维护状态，用装饰器注册比定义子类更自然。同时，注册表在导入时自动生效，不需要额外的插件发现机制，降低了使用门槛。

### 22.2 自定义优势估计器

优势估计器的注册表定义在 `core_algos.py` 中：

`# 文件: verl/trainer/ppo/core_algos.py L113-134`

```python
ADV_ESTIMATOR_REGISTRY: dict[str, Any] = {}

def register_adv_est(name_or_enum: str | AdvantageEstimator) -> Any:
    def decorator(fn):
        name = name_or_enum.value if isinstance(name_or_enum, Enum) else name_or_enum
        if name in ADV_ESTIMATOR_REGISTRY and ADV_ESTIMATOR_REGISTRY[name] != fn:
            raise ValueError(...)
        ADV_ESTIMATOR_REGISTRY[name] = fn
        return fn
    return decorator
```

框架内置了丰富的估计器，包括 GAE、GRPO、RLOO、REINFORCE++、ReMax、GPG、OPO、GDPO 等共计十余种。这些估计器通过 `AdvantageEstimator` 枚举类定义了标准名称，但注册表同时接受字符串和枚举值，使用更灵活。

`# 文件: verl/trainer/ppo/core_algos.py L88-110`

要添加自定义的优势估计器，只需编写一个符合约定签名的函数并用装饰器注册即可：

```python
from verl.trainer.ppo.core_algos import register_adv_est

@register_adv_est("my_custom_estimator")
def compute_my_advantage(token_level_scores, response_mask,
                         index, **kwargs):
    # 实现自定义优势计算逻辑
    advantages = ...
    returns = ...
    return advantages, returns
```

然后在配置中设置 `algorithm.adv_estimator=my_custom_estimator` 即可。`get_adv_estimator_fn()` 会在运行时从注册表查找对应函数。注册表还内置了重复注册检测——如果同一名称被注册了两个不同的函数，会抛出明确的错误信息，防止意外覆盖。

`# 文件: verl/trainer/ppo/core_algos.py L137-150`

需要注意的是，自定义估计器的 Python 文件必须在训练启动前被导入，否则装饰器不会执行、注册不会生效。最简单的做法是在模型配置的 `external_lib` 字段中指定自定义模块路径，verl 会在初始化时自动加载。

### 22.3 自定义策略损失

策略损失函数采用完全相同的注册表模式：

`# 文件: verl/trainer/ppo/core_algos.py L50-67`

```python
POLICY_LOSS_REGISTRY: dict[str, PolicyLossFn] = {}

def register_policy_loss(name: str) -> Callable[[PolicyLossFn], PolicyLossFn]:
    def decorator(func: PolicyLossFn) -> PolicyLossFn:
        POLICY_LOSS_REGISTRY[name] = func
        return func
    return decorator
```

内置策略损失包括：

| 损失名称 | 说明 |
|----------|------|
| `vanilla` | 标准 PPO clip 损失 |
| `dppo_tv` | DPPO 全变差约束 |
| `dppo_kl` | DPPO KL 散度约束 |
| `gspo` | Group Sparse Policy Optimization |
| `sapo` | Sample-Adaptive Policy Optimization |
| `gpg` | Generalized Policy Gradient |
| `cispo` | CISPO 损失 |

自定义策略损失需要符合 `PolicyLossFn` 类型签名：接收 `old_log_prob`、`log_prob`、`advantages`、`response_mask`、`loss_agg_mode`、`config` 和 `rollout_log_probs`，返回 `(loss_tensor, metrics_dict)` 元组。

```python
from verl.trainer.ppo.core_algos import register_policy_loss

@register_policy_loss("my_loss")
def compute_my_loss(old_log_prob, log_prob, advantages,
                    response_mask, loss_agg_mode, config=None,
                    rollout_log_probs=None):
    ratio = torch.exp(log_prob - old_log_prob)
    loss = -(ratio * advantages * response_mask).sum()
    return loss, {"custom_metric": ratio.mean().item()}
```

### 22.4 自定义奖励函数

奖励函数的扩展走两条路径。第一条是通过配置指定外部 Python 文件：

`# 文件: verl/trainer/ppo/reward.py L50-86`

在配置中设置：

```yaml
reward:
  custom_reward_function:
    path: /path/to/my_reward.py
    name: compute_reward
    reward_kwargs:
      temperature: 0.5
```

框架会通过 `load_extern_object()` 动态加载指定文件中的函数，并用 `functools.partial` 将 `reward_kwargs` 预绑定。这种设计的好处是奖励函数可以完全独立于框架代码维护。

第二条路径是自定义 `RewardManager`。`load_reward_manager()` 支持两种来源：`register`（从内置注册表加载）和 `importlib`（从外部模块加载）。

`# 文件: verl/trainer/ppo/reward.py L89-149`

自定义 RewardManager 需要继承 `RewardManagerBase`，实现 reward 评分逻辑。当配置 `reward_manager.source=importlib` 时，框架会根据 `module.path` 和 `name` 动态导入用户实现。

值得一提的是，verl 的奖励函数还支持异步执行。如果用户提供的函数是 `async def` 定义的协程函数，框架会自动检测并使用异步调用路径，这对需要调用外部 API（如代码沙箱）的奖励函数特别有用。框架还内置了 sandbox fusion 支持，可以通过配置 `reward.sandbox_fusion.url` 指定代码执行沙箱的地址，并通过信号量控制并发数。

`# 文件: verl/trainer/ppo/reward.py L83-86`

### 22.5 自定义 Rollout 引擎

Rollout 引擎的扩展通过 `BaseRollout` 抽象类实现。所有 rollout 实现必须继承此类并实现三个核心方法：

`# 文件: verl/workers/rollout/base.py L29-80`

| 方法 | 用途 |
|------|------|
| `resume(tags)` | 恢复 GPU 显存中的权重或 KV cache |
| `update_weights(weights)` | 更新 rollout 模型权重 |
| `release()` | 释放 GPU 显存资源 |

`BaseRollout` 的构造函数接收 `RolloutConfig`、`HFModelConfig` 和 `DeviceMesh`，自动将 OmegaConf 配置转换为类型安全的 dataclass。要集成新的推理引擎（如 TensorRT-LLM），只需实现这三个抽象方法和 `generate_sequences()` 即可。

`resume` 和 `release` 方法的设计体现了混合引擎的资源管理需求：在训练阶段，rollout 引擎的权重和 KV cache 需要释放以腾出显存；切换到推理阶段时，再通过 `resume` 恢复。这种按需加载的模式是 verl 在单组 GPU 上同时运行训练和推理的关键。

此外，Agent Loop 场景下还有 `RolloutReplica` 抽象类，定义了独立推理服务的接口。与 `BaseRollout` 不同，`RolloutReplica` 运行在独立的推理服务器上，通过 RPC 接收请求并返回结果，适用于多步推理需要频繁调用模型的场景。

`# 文件: verl/workers/rollout/replica.py L70`

训练引擎的扩展则通过 `EngineRegistry` 完成，使用 `@EngineRegistry.register` 装饰器按 `model_type`、`backend` 和 `device` 三个维度注册，详见第二十三章。

### 本章小结

本章系统介绍了 verl 的四大自定义扩展点：优势估计器通过 `register_adv_est` 装饰器注册，策略损失通过 `register_policy_loss` 注册，奖励函数支持外部文件加载和自定义 RewardManager 两种模式，Rollout 引擎通过继承 `BaseRollout` 扩展。所有扩展点遵循统一的注册表模式，用户无需修改框架源码即可注入自定义逻辑——这是 verl 可扩展性设计的核心体现。建议读者在实现自定义扩展时，参考框架内置实现的代码风格和参数规范，以确保与训练主循环的无缝集成。
