## 第二十三章 硬件适配层

> "真正的工程化框架不会将自己绑定在某一种硬件上。verl 通过设备抽象层和引擎注册表，实现了对 CUDA GPU、华为 Ascend NPU 等多种硬件的统一支持。"

### 23.1 设备抽象层设计

verl 的硬件适配从 `verl/utils/device.py` 开始。这个模块在导入时自动检测当前环境的硬件类型，并提供一系列统一接口。

`# 文件: verl/utils/device.py L22-47`

核心检测逻辑分两步：首先检查 `torch.npu` 模块是否存在（由 `torch_npu` 包注入），然后调用 `torch.npu.is_available()` 确认设备是否可用。检测结果缓存为模块级变量 `is_cuda_available` 和 `is_npu_available`，避免重复探测。

基于这两个布尔标志，模块提供了以下统一的硬件抽象接口：

| 函数 | 功能 | CUDA 返回值 | NPU 返回值 |
|------|------|------------|-----------|
| `get_device_name()` | 设备类型字符串 | `"cuda"` | `"npu"` |
| `get_resource_name()` | Ray 资源名称 | `"GPU"` | `"NPU"` |
| `get_nccl_backend()` | 通信后端 | `"nccl"` | `"hccl"` |
| `get_visible_devices_keyword()` | 可见设备环境变量 | `CUDA_VISIBLE_DEVICES` | `ASCEND_RT_VISIBLE_DEVICES` |
| `get_torch_device()` | PyTorch 设备模块 | `torch.cuda` | `torch.npu` |

`# 文件: verl/utils/device.py L50-104`

为什么要抽象这一层？因为不同硬件在设备管理、分布式通信、内存分配等方面使用完全不同的 API。如果框架代码中到处写 `torch.cuda.xxx`，适配新硬件将是一场灾难。通过这层抽象，上层代码只需调用 `get_device_name()` 和 `get_nccl_backend()`，无需关心底层硬件细节。

### 23.2 CUDA GPU 支持

CUDA GPU 是 verl 的默认硬件后端，支持最为完整。除了基础设备管理外，`device.py` 还提供了 GPU 特有的优化接口：

`# 文件: verl/utils/device.py L132-146`

`set_expandable_segments()` 控制 CUDA 内存分配器的可扩展段特性——开启后，分配器可以扩展已有的内存段而非申请新段，有效减少显存碎片化导致的 OOM。这对大模型训练尤为重要，因为模型权重、激活值和 KV cache 的内存分配模式差异巨大。

`get_device_capability()` 查询 GPU 的计算能力版本号（如 Ampere 为 8.0，Hopper 为 9.0），框架可据此自动启用 Flash Attention 等硬件特定优化。

`# 文件: verl/utils/device.py L170-184`

此外，`is_support_ipc()` 函数检测当前设备是否支持进程间通信（IPC）。对于 CUDA GPU 始终返回 `True`，对于 NPU 则需要检查驱动版本和 CANN 工具包版本是否满足最低要求（软件版本 >= 25.3.rc1，CANN >= 8.3.rc1）。IPC 支持决定了框架能否使用共享内存进行跨进程的张量传输，对训练性能有直接影响。

`# 文件: verl/utils/device.py L298-324`

### 23.3 华为 Ascend NPU 适配（MindSpeed）

verl 对华为 Ascend NPU 的支持是国内开源 LLM 训练框架中较为完整的实现之一。适配工作涉及三个层面。

**依赖层**：`requirements-npu.txt` 定义了 NPU 环境的额外依赖。该文件包含了与主 `requirements.txt` 相同的基础依赖（如 accelerate、hydra-core、ray 等），并额外添加了 `triton-ascend==3.2.0`——这是华为为 Ascend 芯片提供的 Triton 编译器后端，使得部分基于 Triton 编写的自定义算子可以在 NPU 上运行。

`# 文件: requirements-npu.txt L21`

**设备层**：`auto_set_device()` 函数在训练开始时自动检测 NPU 环境，将配置中的设备类型从默认的 `cuda` 改为 `npu`。同时，NPU 版本兼容性检查（`check_ipc_version_support()`）确保驱动版本和 CANN 工具包版本满足 IPC 通信的最低要求。

`# 文件: verl/utils/device.py L149-167`

**引擎层**：`MindspeedEngineWithLMHead` 继承自 Megatron 引擎，通过 MindSpeed 的 `repatch` 机制将 Megatron 的 Transformer 实现替换为 NPU 优化版本。

`# 文件: verl/workers/engine/mindspeed/transformer_impl.py L33-49`

```python
@EngineRegistry.register(model_type="language_model",
                         backend="megatron", device="npu")
class MindspeedEngineWithLMHead(MegatronEngineWithLMHead):
    def __init__(self, model_config, engine_config,
                 optimizer_config, checkpoint_config):
        super().__init__(...)
        repatch_config = self.engine_config.get(
            "override_transformer_config", {})
        repatch_config["use_flash_attn"] = True
        if self.engine_config.context_parallel_size > 1:
            repatch_config["context_parallel_size"] = (
                self.engine_config.context_parallel_size)
        repatch(repatch_config)
```

注意注册时指定了 `device="npu"`——这意味着当框架检测到 NPU 硬件时，`EngineRegistry.get_engine_cls("language_model", "megatron")` 会自动返回 `MindspeedEngineWithLMHead` 而非标准的 `MegatronEngineWithLMHead`。用户无需任何代码改动，硬件切换完全透明。

`repatch` 的工作原理值得深入理解：它在运行时动态替换 Megatron 内部的 Transformer 层实现，将 CUDA 算子替换为 NPU 优化的等价实现。通过配置 `override_transformer_config`，用户可以控制替换的具体行为，例如启用 Flash Attention（`use_flash_attn=True`）或配置上下文并行度（`context_parallel_size`）。这种"打补丁"的方式避免了维护一份完整的 NPU 版 Megatron 分支，大幅降低了代码维护成本。

### 23.4 多硬件统一接口——EngineRegistry

`EngineRegistry` 是连接设备抽象层和训练引擎的桥梁。它采用三级键索引：`model_type → backend → device`。

`# 文件: verl/workers/engine/base.py L264-334`

```python
class EngineRegistry:
    _engines = {}

    @classmethod
    def register(cls, model_type, backend, device="cuda"):
        def decorator(engine_class):
            # 按 model_type → backend → device 三级索引注册
            ...
            return engine_class
        return decorator

    @classmethod
    def get_engine_cls(cls, model_type, backend):
        device = get_device_name()  # 自动检测当前设备
        return cls._engines[model_type][backend][device]
```

`get_engine_cls()` 在查找引擎类时，自动调用 `get_device_name()` 获取当前设备类型，实现了"同一份配置，不同硬件自动适配"。当前已注册的引擎覆盖多种组合：

| model_type | backend | device | 引擎类 |
|-----------|---------|--------|--------|
| `language_model` | `fsdp`/`fsdp2` | `cuda`/`npu` | `FSDPEngineWithLMHead` |
| `language_model` | `megatron` | `cuda` | `MegatronEngineWithLMHead` |
| `language_model` | `megatron` | `npu` | `MindspeedEngineWithLMHead` |
| `language_model` | `torchtitan` | `cuda`/`npu` | `TorchTitanEngineWithLMHead` |
| `language_model` | `veomni` | `cuda`/`npu` | `VeOmniEngineWithLMHead` |
| `value_model` | `fsdp`/`fsdp2` | `cuda`/`npu` | `FSDPEngineWithValueHead` |
| `value_model` | `megatron` | `cuda` | `MegatronEngineWithValueHead` |

这种设计使得支持新硬件只需三步：实现设备检测函数、编写对应的引擎类、用 `@EngineRegistry.register` 注册。框架的核心训练逻辑完全不需要修改。

从表中可以看出，FSDP 后端同时支持 CUDA 和 NPU 两种设备，这是因为 FSDP 基于 PyTorch 原生 API 实现，而 `torch_npu` 扩展包已经为 PyTorch 的分布式原语提供了 NPU 适配。相比之下，Megatron 后端在 NPU 上需要单独的 MindSpeed 引擎，因为 Megatron 内部大量使用了 CUDA 特有的算子（如自定义的 fused kernel），这些算子需要在 NPU 上用 Ascend 原生实现替换。

值得一提的是，verl 的设备抽象层设计参考了 PyTorch 的 torchtune 项目（`torchtune.utils._device`），但针对 RLHF 训练场景做了扩展，例如增加了 Ray 资源名称映射和分布式通信后端选择等功能。这种站在成熟开源项目肩膀上的做法，既保证了设计质量，又避免了重复造轮子。

`# 文件: verl/utils/device.py L1-9`

### 本章小结

本章解析了 verl 的硬件适配架构。`device.py` 提供设备检测和统一接口抽象，屏蔽了 CUDA/NPU/CPU 的底层差异。华为 Ascend NPU 通过 MindSpeed 的 `repatch` 机制实现了 Megatron 引擎的透明替换。`EngineRegistry` 的三级索引（model_type → backend → device）确保同一份配置在不同硬件上自动选择正确的引擎实现。这套架构是 verl 跨硬件可移植性的基石，也为未来支持更多加速器（如 AMD ROCm、AWS Trainium 等）奠定了坚实的基础。
