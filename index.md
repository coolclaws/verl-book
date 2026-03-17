---
layout: home

hero:
  name: verl 源码解析
  text: 字节跳动开源 LLM 强化学习训练框架
  tagline: 3D-HybridEngine 与 PPO/GRPO 实现剖析
  image:
    src: /logo.png
    alt: verl
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: 完整目录
      link: /contents
    - theme: alt
      text: GitHub
      link: https://github.com/volcengine/verl

features:
  - icon:
      src: /icons/architecture.svg
    title: 3D-HybridEngine 架构
    details: 深入剖析 Actor-Rollout-Ref 三合一混合引擎，理解训练与推理阶段的 GPU 内存复用策略
  - icon:
      src: /icons/algorithm.svg
    title: PPO/GRPO 算法实现
    details: 从优势估计到策略损失，逐行解读 GAE、GRPO、RLOO 等十余种强化学习算法的工程实现
  - icon:
      src: /icons/distributed.svg
    title: Ray 分布式编排
    details: 解析基于 Ray 的 Master-Worker 分布式训练架构，Worker 角色分配与 ResourcePool 调度机制
  - icon:
      src: /icons/engine.svg
    title: 多后端引擎适配
    details: 对比 FSDP、Megatron、TorchTitan、VeOmni 四大训练后端，以及 vLLM、SGLang 推理引擎集成
---
