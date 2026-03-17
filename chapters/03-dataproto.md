## 第三章 DataProto 数据协议

> "在分布式系统中，数据的传输协议决定了系统的上限。DataProto 是 verl 中一切数据流动的通用语言。"

### 设计动机

RL 训练流程中，不同模块之间需要传递多种类型的数据：token ID 是张量，奖励信号是张量，而 prompt 文本、数据来源等元信息则不是。verl 设计了 `DataProto` 作为统一的数据容器，将张量数据和非张量数据封装在同一个对象中，免去了在模块间传递时反复打包解包的麻烦。

`# 文件: verl/protocol.py L316-327`

### DataProto 核心结构

`DataProto` 是一个 `@dataclass`，包含三个字段：

- **`batch`**：`TensorDict` 类型，存放所有张量数据（如 `input_ids`、`attention_mask`、`log_probs`）
- **`non_tensor_batch`**：`dict[str, np.ndarray]` 类型，存放非张量数据（如 `data_source`、`uid`），使用 `dtype=object` 的 NumPy 数组
- **`meta_info`**：普通字典，存放全局元信息（不随 batch 维度切分）

为什么选择 `TensorDict` 而非普通字典？因为 `TensorDict` 支持**像操作单个张量一样操作一组张量**——切片、索引、拼接、转设备等操作会自动应用到所有内含的张量上。

`# 文件: verl/protocol.py L453-476`

`check_consistency` 方法确保 `batch` 和 `non_tensor_batch` 的第一维大小一致，且所有非张量数据都是 NumPy 数组。这种强制一致性检查在 `__post_init__` 中自动触发，及早暴露数据错误。

### DataProtoItem：单条记录

当用整数索引访问 `DataProto` 时，返回的不是 `DataProto` 而是 `DataProtoItem`：

`# 文件: verl/protocol.py L308-313`

```python
@dataclass
class DataProtoItem:
    batch: TensorDict = None
    non_tensor_batch: dict = field(default_factory=dict)
    meta_info: dict = field(default_factory=dict)
```

这一区分是为了语义清晰：`DataProto` 代表一个批次，`DataProtoItem` 代表批次中的一条记录。两者共享 `meta_info`（因为元信息是全局的），但 `batch` 和 `non_tensor_batch` 会被逐条拆分。

### 序列化与反序列化

在 Ray 分布式环境中，`DataProto` 需要在进程间高效传输。verl 实现了自定义的 `__getstate__` 和 `__setstate__` 方法：

`# 文件: verl/protocol.py L376-423`

默认路径使用 `torch.save/load` 序列化 `TensorDict`，同时支持通过环境变量 `VERL_DATAPROTO_SERIALIZATION_METHOD=numpy` 切换到纯 NumPy 序列化。NumPy 路径将每个张量展平为 `uint8` 字节流，避免了 `torch.save` 的 pickle 开销。

`# 文件: verl/protocol.py L240-292`

`serialize_tensordict` 和 `deserialize_tensordict` 函数处理了普通张量和嵌套张量（Nested Tensor）两种情况，后者通过逐条序列化再重组来实现。

### pad/unpad 操作

在数据并行场景下，批量大小需要能被 Worker 数量整除。verl 提供了 `pad_dataproto_to_divisor` 和 `unpad_dataproto` 函数对：

`# 文件: verl/protocol.py L73-105`

填充策略很巧妙——当需要填充时，直接从已有数据中复制前 N 条来填充，而非创建全零数据。这避免了引入无意义的"零样本"对训练产生干扰。

### fold/unfold 批次维度

`fold_batch_dim` 和 `unfold_batch_dim` 用于在单维批次和多维批次之间转换：

`# 文件: verl/protocol.py L201-237`

典型场景是 GRPO 算法中，每个 prompt 生成 N 个回复。`fold` 将 `[batch * N, seq_len]` 重塑为 `[batch, N, seq_len]`，便于按 prompt 分组计算优势；`unfold` 则做逆操作。这两个函数同时处理 `TensorDict` 和 `non_tensor_batch`，保证两者的维度变换一致。

### 工厂方法与数据加载

`DataProto.from_dict` 和 `from_single_dict` 提供了从字典创建实例的便捷方式：

`# 文件: verl/protocol.py L478-539`

`from_single_dict` 自动按类型分流——`torch.Tensor` 放入 `batch`，`np.ndarray` 放入 `non_tensor_batch`，无需调用者手动区分。

### 本章小结

`DataProto` 是 verl 数据流的基石，它通过 `TensorDict` + `non_tensor_batch` + `meta_info` 三层结构统一了张量与非张量数据的传输。自定义序列化、pad/unpad、fold/unfold 等操作覆盖了分布式 RL 训练中的典型数据操作需求。理解 `DataProto`，就掌握了 verl 中模块间通信的"通用语言"。
