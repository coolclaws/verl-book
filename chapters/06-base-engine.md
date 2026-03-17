## 第六章 BaseEngine 引擎抽象

> "抽象的价值不在于隐藏复杂性，而在于定义正确的接口边界。BaseEngine 定义了训练引擎的契约，让 FSDP、Megatron、TorchTitan 可以各自发挥优势。"

### 引擎接口设计

`# 文件: verl/workers/engine/base.py L29-35`

`BaseEngine` 是所有训练引擎的抽象基类，它定义了训练引擎必须实现的核心接口：

| 方法 | 职责 | 调用时机 |
|------|------|----------|
| `initialize()` | 加载模型、优化器、学习率调度器 | Worker 初始化阶段 |
| `train_mode()` | 切换到训练模式 | 进入训练循环前 |
| `eval_mode()` | 切换到评估模式 | 进入推理/评估前 |
| `forward_backward_batch()` | 前向+反向传播 | 每个训练/推理步 |
| `optimizer_step()` | 优化器更新 | 反向传播后 |
| `get_per_tensor_param()` | 获取逐张量参数 | 权重同步到推理引擎 |

`# 文件: verl/workers/engine/base.py L45-55`

两个属性方法 `is_param_offload_enabled` 和 `is_optimizer_offload_enabled` 被声明为 `@abstractmethod`，强制每个引擎实现必须明确自己的 offload 策略。这是因为 offload 行为直接影响 `BaseEngineCtx` 的上下文切换逻辑。

### train_batch 与 infer_batch 模板方法

`# 文件: verl/workers/engine/base.py L112-148`

`BaseEngine` 提供了两个**模板方法**（Template Method 模式），封装了训练和推理的标准流程：

```python
def train_batch(self, data, loss_function):
    self.optimizer_zero_grad()
    outputs = self.forward_backward_batch(data, loss_function, forward_only=False)
    grad_norm = self.optimizer_step()
    if self.is_mp_src_rank_with_outputs():
        outputs["metrics"]["grad_norm"] = grad_norm
    return outputs

def infer_batch(self, data, loss_function=None):
    with torch.no_grad():
        outputs = self.forward_backward_batch(data, loss_function, forward_only=True)
    return outputs
```

子类只需实现 `forward_backward_batch`、`optimizer_step` 等原子操作，`train_batch` 的编排逻辑由基类统一处理。这种设计确保了**一致的训练流程**——无论使用 FSDP 还是 Megatron，梯度归零→前向反向→优化器更新的顺序不会出错。

`is_mp_src_rank_with_outputs` 方法用于判断当前 rank 是否是模型并行组中需要输出结果的 rank。在流水线并行中，只有最后一个 stage 才有 loss 输出，这个方法避免了其他 rank 尝试写入不存在的 metrics。

### BaseEngineCtx：训练/推理上下文管理

`# 文件: verl/workers/engine/base.py L229-261`

`BaseEngineCtx` 是一个上下文管理器，封装了训练态和推理态之间的**参数搬运逻辑**：

```python
def __enter__(self):
    self._context_switch(get_device_name())  # 搬到 GPU
    self.engine.mode = self.mode

def __exit__(self, exc_type, exc_val, exc_tb):
    self._context_switch("cpu")              # 搬回 CPU
    self.engine.mode = None
```

`_context_switch` 方法根据 `mode`（train/eval）决定搬运什么：
- **eval 模式**：只搬运模型参数（如果开启了 param offload）
- **train 模式**：搬运模型参数 + 优化器状态 + 梯度缓冲区

这种设计的动机是 **HybridEngine 的显存管理**。当 Actor 从训练态切换到推理态时，优化器状态和梯度可以卸载到 CPU，为推理引擎腾出显存。`disable_auto_offload` 参数允许在不需要自动搬运时（如模型本身已在 GPU 上）跳过这一步。

### EngineRegistry：引擎注册表

`# 文件: verl/workers/engine/base.py L264-334`

`EngineRegistry` 实现了**工厂模式**，通过三维键 `(model_type, backend, device)` 索引具体的引擎类：

```python
@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device="cuda")
class FSDPEngine(BaseEngine):
    ...
```

注册时支持列表参数——`backend=["fsdp", "fsdp2"]` 会同时注册两个键。查询时通过 `get_engine_cls` 自动检测当前设备类型：

`# 文件: verl/workers/engine/base.py L310-318`

```python
@classmethod
def get_engine_cls(cls, model_type, backend):
    device = get_device_name()  # 自动检测 cuda/npu
    return cls._engines[model_type][backend][device]
```

这种设计使得同一个 `backend="fsdp"` 在 NVIDIA GPU 和华为 NPU 上可以注册不同的引擎实现，实现了对多硬件平台的透明支持。

### 已注册的引擎实现

`# 文件: verl/workers/engine/__init__.py L14-55`

verl 通过 `__init__.py` 中的条件导入注册了五类引擎：

- **FSDPEngine / FSDPEngineWithLMHead**：基于 PyTorch FSDP 的默认引擎
- **TorchTitanEngine**：基于 TorchTitan 的引擎（需额外安装）
- **VeOmniEngine**：字节跳动 VeOmni 框架引擎
- **MindspeedEngine**：华为 Mindspeed 引擎（NPU 专用）
- **MegatronEngine**：基于 Megatron-LM 的引擎

每个引擎的导入都包裹在 `try/except ImportError` 中，实现了**可选依赖**——用户只需安装自己使用的后端，无需安装所有依赖。

### LoRA 支持

`# 文件: verl/workers/engine/base.py L222-226`

`disable_adapter` 方法返回一个上下文管理器，用于在 LoRA 模型上临时禁用 adapter。默认实现返回 `nullcontext()`（无操作），具体引擎可以重写此方法以支持"使用同一模型既做 Actor 又做 Reference"的场景——禁用 LoRA adapter 后的模型就是原始参考策略。

### 本章小结

`BaseEngine` 通过抽象接口定义了训练引擎的契约，通过模板方法统一了训练/推理流程，通过 `BaseEngineCtx` 封装了态切换的显存管理，通过 `EngineRegistry` 实现了多后端、多设备的动态注册。这套设计让 verl 可以在不修改上层训练逻辑的前提下，灵活切换底层训练引擎。
