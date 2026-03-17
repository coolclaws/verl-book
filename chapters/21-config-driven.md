## 第二十一章 配置驱动的训练

> "一个好的训练框架应该让用户通过修改配置文件而非源代码来完成绝大多数实验。verl 借助 Hydra 实现了这一目标。"

### 21.1 Hydra 配置加载流程

verl 的 PPO 训练入口是 `main_ppo.py` 中的 `main()` 函数，它使用 `@hydra.main` 装饰器声明配置路径和默认配置文件名。

`# 文件: verl/trainer/main_ppo.py L35-45`

```python
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    run_ppo(config)
```

Hydra 会自动扫描 `verl/trainer/config/` 目录，以 `ppo_trainer.yaml` 为根配置，然后根据 `defaults` 列表递归合并子配置。这种"组合式配置"是 Hydra 的核心能力——每个组件（actor、critic、rollout、reward 等）拥有独立的配置文件，根配置只负责声明组合关系。

为什么选择 Hydra 而非 argparse 或纯 YAML？因为 Hydra 原生支持配置组合、命令行覆盖、多运行（multirun）和变量插值，这些特性在大规模分布式训练实验中极为重要。此外，Hydra 自动将运行时配置和覆盖参数保存到输出目录中的 `.hydra/` 文件夹，确保每次实验的完整可复现性——这在需要对比数十组超参数的 RLHF 研究中不可或缺。

值得注意的是，`main()` 函数在将配置传递给 `run_ppo()` 之前，还调用了 `migrate_legacy_reward_impl(config)` 进行向后兼容处理。这体现了 verl 在配置演进中的务实策略：新版本改进了配置结构，但通过迁移函数确保旧配置文件仍然可用，降低用户的升级成本。

### 21.2 典型 PPO 训练配置

根配置 `ppo_trainer.yaml` 通过 `defaults` 列表组合各组件配置：

`# 文件: verl/trainer/config/ppo_trainer.yaml L8-43`

| defaults 条目 | 含义 | 配置文件示例 |
|---------------|------|-------------|
| `model_engine: dp` | 模型引擎类型 | `model_engine/dp.yaml` |
| `actor@actor_rollout_ref.actor` | Actor 配置挂载到指定路径 | `actor/dp_actor.yaml` |
| `data@data` | 数据配置 | `data/legacy_data.yaml` |
| `rollout@actor_rollout_ref.rollout` | Rollout 配置 | `rollout/rollout.yaml` |
| `reward@reward` | 奖励配置 | `reward/reward.yaml` |

`defaults` 中的 `${model_engine}` 是变量插值——当 `model_engine` 被设置为 `dp` 时，actor 配置会自动解析为 `dp_actor.yaml`；若切换为 `megatron`，则自动加载 `megatron_actor.yaml`。这意味着用户只需改一个字段就能切换整个并行策略。

根配置还直接定义了算法超参数和训练器设置：

`# 文件: verl/trainer/config/ppo_trainer.yaml L61-101`

关键算法参数包括 `gamma`（折扣因子，默认为 1.0）、`lam`（GAE 的偏差-方差权衡参数，默认为 1.0）、`adv_estimator`（优势估计器类型，默认为 `gae`）以及 KL 控制配置。这些参数在配置中使用 `_target_` 字段标注对应的 dataclass 类型，以便通过 `omega_conf_to_dataclass` 自动转换为类型安全的 Python 对象。

训练器配置（`trainer` 节）则控制训练过程的工程参数：`nnodes` 和 `n_gpus_per_node` 指定集群规模，`total_epochs` 或 `total_training_steps` 控制训练时长，`save_freq` 控制 checkpoint 保存频率，`resume_mode` 支持自动恢复（`auto`）、禁用恢复（`disable`）和指定路径恢复（`resume_path`）三种模式。`logger` 字段支持同时输出到控制台和 Wandb，方便实验追踪。

`# 文件: verl/trainer/config/ppo_trainer.yaml L115-188`

`# 文件: verl/trainer/config/algorithm.py L26-41`

### 21.3 配置覆盖与组合

Hydra 的强大之处在于命令行覆盖。以下是一个典型的训练启动命令：

```bash
python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.n_gpus_per_node=4 \
    trainer.total_epochs=5 \
    actor_rollout_ref.actor.strategy=fsdp \
    +experiment=my_custom_exp
```

覆盖规则简洁而强大：使用点号路径指定嵌套字段，`+` 前缀添加新字段，`~` 前缀删除字段。这让研究者可以在不复制配置文件的情况下快速迭代实验。verl 的 `examples/ppo_trainer/` 目录提供了丰富的启动脚本示例，涵盖 DeepSeek、Qwen、Gemma 等多种模型在不同并行策略下的训练配置，是学习配置覆盖用法的最佳参考。

Hydra 的 multirun 功能还支持网格搜索式的超参数扫描：

```bash
python -m verl.trainer.main_ppo -m \
    algorithm.adv_estimator=grpo,rloo,reinforce_plus_plus \
    algorithm.kl_ctrl.kl_coef=0.001,0.01,0.1
```

上述命令会自动生成 3x3=9 组实验，每组使用不同的优势估计器和 KL 系数组合。

verl 还通过 `validate_config()` 函数在训练开始前检查配置一致性——例如，当不使用 critic 时确保不会误启相关 worker，当使用 KL loss 时确保 reference policy 已配置。

`# 文件: verl/trainer/main_ppo.py L299-303`

### 21.4 从配置到训练的完整路径

理解了配置系统后，让我们追踪从配置到训练的完整路径：

1. **配置加载**：Hydra 合并 `defaults` 列表中的所有 YAML 文件，应用命令行覆盖，生成统一的 `OmegaConf` 对象。

2. **设备自动检测**：`auto_set_device(config)` 检测硬件环境，自动将 `trainer.device` 设置为 `cuda` 或 `npu`。

3. **Ray 初始化**：`run_ppo()` 函数初始化 Ray 集群，将配置中的 `runtime_env` 合并到 Ray 运行时环境中。

`# 文件: verl/trainer/main_ppo.py L59-78`

4. **TaskRunner 调度**：创建 `TaskRunner` Ray remote actor，在其 `run()` 方法中完成 Worker 注册、数据集创建和 `RayPPOTrainer` 初始化。

`# 文件: verl/trainer/main_ppo.py L269-359`

5. **Worker 注册**：`add_actor_rollout_worker()` 根据 `actor.strategy` 字段（`fsdp`、`megatron` 等）动态导入对应的 Worker 类，并注册到角色映射表中。

`# 文件: verl/trainer/main_ppo.py L123-178`

6. **训练启动**：调用 `trainer.init_workers()` 创建分布式 Worker 进程组，然后 `trainer.fit()` 启动训练循环。

这条路径清楚地展示了 verl 的设计哲学：配置是唯一的控制面，所有运行时行为都由配置决定，代码只负责执行配置描述的意图。

值得强调的是第 5 步中的策略选择逻辑。`add_actor_rollout_worker()` 根据 `actor.strategy` 字段动态导入不同的 Worker 类——`fsdp` 和 `fsdp2` 导入 `AsyncActorRolloutRefWorker`，`megatron` 导入 Megatron 版本的同名类。这种延迟导入设计意味着用户不需要安装所有后端的依赖；如果只使用 FSDP 训练，完全不需要安装 Megatron-LM。配置驱动不仅控制了运行时行为，还间接控制了依赖关系，这是一个精巧的工程决策。

`# 文件: verl/trainer/main_ppo.py L151-174`

此外，配置中的 `use_legacy_worker_impl` 字段提供了新旧 Worker 实现之间的平滑过渡。设置为 `auto` 时框架自动选择，`disable` 则强制使用新的 `ActorRolloutRefWorker` 实现。这种渐进式迁移策略在大型项目中非常实用——用户可以按自己的节奏完成升级，而不会被强制中断现有工作流。

### 本章小结

本章详细解析了 verl 的 Hydra 配置系统。根配置 `ppo_trainer.yaml` 通过 `defaults` 组合各组件配置，变量插值实现了"改一处切全局"的效果。`_target_` 字段将 YAML 配置与 Python dataclass 绑定，确保类型安全。从配置加载到训练启动的完整路径展示了"配置即代码"的设计理念，使研究者可以通过命令行覆盖快速迭代实验而无需修改源码。
