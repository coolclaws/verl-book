import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'verl 源码解析',
  description: '字节跳动开源 LLM 强化学习训练框架，3D-HybridEngine 与 PPO/GRPO 实现剖析',
  lang: 'zh-CN',
  base: '/',

  head: [
    ['link', { rel: 'icon', href: '/logo.png' }],
  ],

  themeConfig: {
    logo: { src: '/logo.png', alt: 'verl' },
    nav: [
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: '目录', link: '/contents' },
      { text: 'GitHub', link: 'https://github.com/coolclaws/verl-book' },
    ],
    sidebar: [
      {
        text: '第一部分：宏观认知',
        items: [
          { text: '01 - 项目概览', link: '/chapters/01-overview' },
          { text: '02 - 仓库结构', link: '/chapters/02-repo-structure' },
        ],
      },
      {
        text: '第二部分：核心抽象',
        items: [
          { text: '03 - DataProto 数据协议', link: '/chapters/03-dataproto' },
          { text: '04 - 配置体系', link: '/chapters/04-config-system' },
          { text: '05 - Worker 基础架构', link: '/chapters/05-worker-architecture' },
          { text: '06 - BaseEngine 引擎抽象', link: '/chapters/06-base-engine' },
        ],
      },
      {
        text: '第三部分：3D-HybridEngine',
        items: [
          { text: '07 - HybridEngine 设计理念', link: '/chapters/07-hybrid-engine-design' },
          { text: '08 - FSDP 后端实现', link: '/chapters/08-fsdp-backend' },
          { text: '09 - Megatron 后端实现', link: '/chapters/09-megatron-backend' },
        ],
      },
      {
        text: '第四部分：算法实现',
        items: [
          { text: '10 - PPO 核心算法', link: '/chapters/10-ppo-core' },
          { text: '11 - GRPO 与算法变体', link: '/chapters/11-grpo-variants' },
          { text: '12 - KL 控制与奖励系统', link: '/chapters/12-kl-reward' },
          { text: '13 - 策略损失函数族', link: '/chapters/13-policy-loss' },
        ],
      },
      {
        text: '第五部分：执行引擎',
        items: [
          { text: '14 - Ray 分布式编排', link: '/chapters/14-ray-orchestration' },
          { text: '15 - Rollout 生成引擎', link: '/chapters/15-rollout-engines' },
          { text: '16 - Actor-Critic 训练流程', link: '/chapters/16-actor-critic-training' },
        ],
      },
      {
        text: '第六部分：高级特性',
        items: [
          { text: '17 - LoRA 与参数高效训练', link: '/chapters/17-lora-peft' },
          { text: '18 - Checkpoint 与容错恢复', link: '/chapters/18-checkpoint' },
          { text: '19 - 性能优化技巧', link: '/chapters/19-performance' },
          { text: '20 - 多模态与 Agent Loop', link: '/chapters/20-multimodal-agent' },
        ],
      },
      {
        text: '第七部分：生态与扩展',
        items: [
          { text: '21 - 配置驱动的训练', link: '/chapters/21-config-driven' },
          { text: '22 - 自定义扩展指南', link: '/chapters/22-custom-extensions' },
          { text: '23 - 硬件适配层', link: '/chapters/23-hardware-backends' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录 A - 推荐阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录 B - 核心类型速查', link: '/chapters/appendix-b-type-reference' },
          { text: '附录 C - 名词解释', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],
    outline: { level: [2, 3], label: '本页目录' },
    search: { provider: 'local' },
    footer: {
      message: '基于 MIT 协议发布',
      copyright: 'Copyright © 2025-present',
    },
  },

  markdown: { lineNumbers: true },

  vite: {
    css: {
      preprocessorOptions: {
        css: {
          additionalData: '',
        },
      },
    },
  },
})
