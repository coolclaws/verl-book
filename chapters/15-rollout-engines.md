# 第十五章 Rollout 生成引擎

> "强化学习的数据来自模型与环境的交互。在 LLM 场景中，rollout 生成引擎就是这个交互的入口——它决定了数据产生的速度与质量。" verl 通过统一的 BaseRollout 抽象，支持 vLLM、SGLang 等多种推理后端。

## BaseRollout 接口

`BaseRollout` 是所有 rollout 引擎的基类，定义了三个核心异步接口：`resume()` 恢复权重和 KV cache 到 GPU，`update_weights()` 将训练后的新权重同步至推理引擎，`release()` 释放 GPU 显存。

`# 文件: verl/workers/rollout/base.py L29-81`

这三个方法都是 `async` 的，这是因为 verl 采用异步服务器模式——推理引擎作为独立的 Ray Actor 运行，与训练进程通过 RPC 通信。同步的 `generate_sequences()` 方法保留为兼容接口，实际已不推荐使用。

构造函数接收三个参数：`RolloutConfig` 控制生成参数，`HFModelConfig` 提供模型配置，`DeviceMesh` 描述设备拓扑。这种设计使得 rollout 引擎能感知分布式环境。

## ROLLOUT_REGISTRY 注册表

verl 用一个简洁的字典注册表管理所有 rollout 引擎实现：

`# 文件: verl/workers/rollout/base.py L83-104`

| 注册键 | 实现类路径 |
|--------|-----------|
| (vllm, async) | vllm_rollout.ServerAdapter |
| (sglang, async) | sglang_rollout.sglang_rollout.ServerAdapter |
| (trtllm, async) | trtllm_rollout.trtllm_rollout.ServerAdapter |

`get_rollout_class()` 函数根据 `(rollout_name, mode)` 元组查找并动态导入对应类。所有引擎统一使用 `async` 模式，即服务器适配器模式。这种注册表模式使得扩展新的推理后端非常简单——只需实现 `BaseRollout` 接口并添加一行注册即可。

## vLLM 异步生成适配

`vllm_rollout` 目录下的 `ServerAdapter` 是 vLLM 的适配层。它不直接管理 vLLM 实例，而是作为客户端通过 Ray Actor Handle 与独立运行的 vLLM 服务器通信。

`# 文件: verl/workers/rollout/vllm_rollout/vllm_rollout.py L61-98`

构造函数中计算了 `replica_rank` 和 `rollout_rank`，用于区分多副本和单副本内的角色。`sleep_level` 控制释放显存的激进程度——level 1 仅释放 KV cache，更高级别会释放模型权重。

权重更新通过分桶 IPC 传输实现。`update_weights()` 方法先异步调用服务器端的 `update_weights_from_ipc`，然后通过 `BucketedWeightSender` 发送权重数据，最后清空 KV cache 以避免使用过期缓存。

`# 文件: verl/workers/rollout/vllm_rollout/vllm_rollout.py L153-184`

## SGLang 结构化生成

SGLang 适配器的整体架构与 vLLM 类似，同样继承 `BaseRollout` 并实现 `ServerAdapter`。差异在于 SGLang 原生支持结构化生成和更灵活的调度策略。

`# 文件: verl/workers/rollout/sglang_rollout/sglang_rollout.py L88-130`

SGLang 通过 `AsyncHttpServerAdapter` 与 HTTP 服务器交互，权重同步使用 `sgl_update_weights` 工具函数。在 FP8 量化场景下，SGLang 会自动注入量化配置到 `hf_config.quantization_config`。

## 权重更新与 KV Cache 管理

权重更新是 rollout 引擎的核心挑战。训练结束后，FSDP 分片的参数需要被聚合并传输到推理引擎。verl 的方案是分桶传输（Bucketed Transfer）。

`# 文件: verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py L73-100`

`BucketedWeightSender` 将模型参数打包到固定大小的通信缓冲区（默认 512 MB），通过 ZMQ IPC 管道发送。这种分桶策略避免了一次性传输全部参数导致的显存峰值。对于不支持 CUDA IPC 的设备（如昇腾 NPU），系统自动回退到共享内存方案。

KV cache 在每次权重更新后必须清空，因为新权重会产生不同的 key/value 表示。这通过 `server_handle.clear_kv_cache.remote()` 完成。

## 本章小结

本章分析了 verl 的 rollout 生成引擎体系。`BaseRollout` 定义了统一的异步接口；注册表模式支持 vLLM、SGLang、TensorRT-LLM 等多后端；vLLM 适配器通过 Ray Actor Handle 和分桶 IPC 实现高效的权重同步；SGLang 提供结构化生成能力。这套设计将推理引擎的复杂性封装在适配器层内，使上层训练循环无需关心底层推理细节。
