## 第四章 配置体系

> "好的配置系统应该让正确的事情容易做，让错误的事情难以发生。verl 的分层配置体系正是如此。"

### BaseConfig：不可变的基石

verl 的所有配置类都继承自 `BaseConfig`，这是一个精巧的 `@dataclass`，同时实现了 `collections.abc.Mapping` 接口：

`# 文件: verl/base_config.py L22-87`

`BaseConfig` 的核心设计决策是**默认不可变**。通过重写 `__setattr__`，一旦字段被初始化，再次赋值就会抛出 `FrozenInstanceError`。这种设计的动机是：在分布式训练中，配置在多个 Worker 间共享，如果允许运行时修改配置，将导致难以调试的一致性问题。

```python
def __setattr__(self, name: str, value):
    if name in self.__dict__ and name not in getattr(self, "_mutable_fields", set()):
        raise FrozenInstanceError(f"Field '{name}' is frozen and cannot be modified")
    super().__setattr__(name, value)
```

但现实中确实存在需要运行时修改的字段（如动态 batch size）。verl 通过 `_mutable_fields` 集合提供了**白名单豁免**机制——只有显式声明为可变的字段才允许修改。

`# 文件: verl/workers/config/engine.py L70-80`

例如 `EngineConfig` 将 `use_dynamic_bsz`、`micro_batch_size_per_gpu` 等字段声明为可变，因为它们需要在运行时根据实际数据量动态调整。

### 为什么实现 Mapping 接口

`BaseConfig` 实现了 `__getitem__`、`__iter__`、`__len__`，使其可以像字典一样使用。这是为了与 OmegaConf 的 `DictConfig` 保持接口兼容——verl 的训练器层仍然大量使用 OmegaConf 配置，而 Worker 层正在逐步迁移到类型安全的 dataclass 配置。`Mapping` 接口让两种配置风格可以无缝混用。

### 分层配置体系

verl 的配置按职责分为三层：

| 层级 | 位置 | 示例 | 职责 |
|------|------|------|------|
| 基础配置 | `trainer/config/` | `CheckpointConfig`、`BaseModelConfig` | 通用配置项 |
| Worker 配置 | `workers/config/` | `FSDPEngineConfig`、`RolloutConfig` | 后端专属配置 |
| 训练流程配置 | YAML 文件 | `ppo_trainer.yaml` | Hydra 入口配置 |

`# 文件: verl/trainer/config/config.py L24-96`

基础配置层定义了 `CheckpointConfig`（检查点保存/加载内容）、`ProfileConfig`（性能分析）和 `BaseModelConfig`（模型路径与 LoRA 配置）等。它们都继承 `BaseConfig`，享有不可变保护。

### Engine 配置继承链

训练引擎配置形成了清晰的继承链：

```
BaseConfig
  └── EngineConfig（通用引擎配置）
        ├── FSDPEngineConfig（FSDP 专属）
        ├── McoreEngineConfig（Megatron 专属）
        ├── TorchtitanEngineConfig（TorchTitan 专属）
        └── VeOmniEngineConfig（VeOmni 专属）
```

`# 文件: verl/workers/config/engine.py L204-251`

`FSDPEngineConfig` 在 `EngineConfig` 的基础上增加了 `wrap_policy`、`fsdp_size`、`reshard_after_forward` 等 FSDP 专属字段，并在 `__post_init__` 中验证 `strategy` 只能是 `fsdp` 或 `fsdp2`。

`McoreEngineConfig` 则增加了 `tensor_model_parallel_size`、`pipeline_model_parallel_size` 等 Megatron 并行配置，体现了不同后端的配置差异。

`# 文件: verl/workers/config/engine.py L121-181`

### Hydra/OmegaConf 集成

verl 的训练入口使用 Hydra + OmegaConf 管理 YAML 配置：

`# 文件: verl/trainer/ppo/ray_trainer.py L30-31`

```python
from omegaconf import DictConfig, OmegaConf, open_dict
```

OmegaConf 的 `DictConfig` 提供了配置合并、命令行覆盖等能力。verl 通过 `omega_conf_to_dataclass` 工具函数将 `DictConfig` 转换为类型安全的 dataclass：

```python
fsdp_config = omega_conf_to_dataclass(self.config.actor.fsdp_config)
```

这种"YAML 定义 → OmegaConf 解析 → dataclass 验证"的三段式流程，兼顾了配置的灵活性（用户可通过命令行覆盖任意字段）和安全性（dataclass 的类型检查和 `__post_init__` 验证）。

### TrainingWorkerConfig：组合模式

`# 文件: verl/workers/config/engine.py L399-411`

`TrainingWorkerConfig` 将模型配置、引擎配置、优化器配置、检查点配置等组合在一起，并预留了 `auto_select_engine_optim_fn` 回调——用户可以传入一个函数，根据模型配置和设备类型自动选择最优的引擎与优化器组合。这是"约定优于配置"思想的体现。

### 本章小结

verl 的配置体系以 `BaseConfig` 的不可变设计为基础，通过继承链实现后端专属配置，通过 `Mapping` 接口兼容 OmegaConf，通过 `_mutable_fields` 白名单平衡安全性与灵活性。这套体系确保了在大规模分布式训练中，配置的一致性和可追溯性。
