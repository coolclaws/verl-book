## 第二章 仓库结构

> "理解一个项目，从它的目录结构开始。目录的组织方式往往反映了架构师对系统边界的思考。"

### 顶层目录组织

verl 仓库的顶层目录清晰地划分了核心库、配置、文档与工程辅助：

```
verl-src/
├── verl/            # 核心 Python 包
├── examples/        # 示例脚本与配置
├── recipe/          # 可复现的训练方案（DAPO、GRPO 等）
├── tests/           # 单元测试与集成测试
├── docs/            # 文档源码（ReadTheDocs）
├── docker/          # 容器化部署
├── scripts/         # 运维脚本
├── pyproject.toml   # 构建配置
└── requirements*.txt # 多环境依赖清单
```

`recipe/` 目录是 verl 的一大特色——它不仅提供示例，更是**可复现的训练方案**，包含了 DAPO、GRPO 等算法在特定模型上的完整配置与预期指标。

### verl/ 包内模块划分

核心包 `verl/` 的模块组织遵循"关注点分离"原则：

| 模块 | 职责 | 关键文件 |
|------|------|----------|
| `protocol.py` | 数据协议（DataProto） | 全框架数据交换的基石 |
| `base_config.py` | 不可变配置基类 | 所有 Config 的父类 |
| `single_controller/` | 分布式编排层 | Worker、WorkerGroup、装饰器 |
| `workers/` | 具体 Worker 实现 | FSDP/Megatron Worker、配置 |
| `trainer/` | 训练器与算法 | PPO Trainer、核心算法 |
| `models/` | 模型适配层 | Monkey Patch、权重转换 |
| `utils/` | 通用工具 | FSDP 工具、设备管理、Profiler |
| `checkpoint_engine/` | 检查点管理 | 异步保存、多格式支持 |
| `experimental/` | 实验性功能 | 异步策略、VLA 等 |

`# 文件: verl/__init__.py L21-35`

入口文件只导出 `DataProto`，这是有意为之——verl 希望用户通过 `DataProto` 这一统一协议与框架交互，而非直接依赖内部模块。

### 核心模块依赖关系

模块间的依赖关系形成了清晰的分层：

```
trainer/（训练编排层）
  ↓ 使用
single_controller/（分布式控制层）
  ↓ 调度
workers/（计算执行层）
  ↓ 依赖
protocol.py + utils/（基础设施层）
```

`single_controller/` 是连接上下的枢纽。它向上为 `trainer/` 提供 `RayWorkerGroup` 等编排原语，向下通过 `@register` 装饰器将 `workers/` 中的方法包装为可远程调用的分布式操作。

`# 文件: verl/single_controller/base/decorator.py L25-47`

`Dispatch` 枚举定义了七种分发模式（如 `ONE_TO_ALL`、`DP_COMPUTE_PROTO`），这些模式决定了数据如何从控制器流向 Worker。

### workers/ 子模块详解

`workers/` 目录是计算逻辑的主要承载者：

- `fsdp_workers.py`：FSDP 后端的 Actor/Rollout/Ref Worker 实现
- `engine/`：训练引擎抽象（BaseEngine）及具体实现（FSDP、Megatron、TorchTitan）
- `config/`：各角色的类型安全配置（engine.py、actor.py、critic.py、rollout.py 等）
- `rollout/`：推理引擎集成（vLLM、SGLang、HF）
- `sharding_manager/`：参数分片与同步管理

`# 文件: verl/workers/config/__init__.py L15-32`

配置模块通过 `__all__` 统一导出所有配置类，使得 `from verl.workers.config import FSDPEngineConfig` 这样的导入既简洁又明确。

### 设计决策：为什么这样组织

verl 将 `single_controller` 和 `workers` 分开，而非合并为一个 `distributed` 模块，原因在于：**控制逻辑和计算逻辑的变更频率不同**。新增一个 RL 算法只需修改 `trainer/`，新增一个训练后端只需扩展 `workers/engine/`，而分布式编排层（`single_controller/`）则相对稳定。这种分离大大降低了贡献者的认知负担。

### 本章小结

verl 的仓库结构以 `protocol.py` 为数据协议基石，`single_controller/` 为分布式编排枢纽，`workers/` 为计算执行层，`trainer/` 为训练编排层，各层通过清晰的接口解耦。理解这一分层结构，是深入源码阅读的前提。
