# 文档导航

本目录提供开源仓库的模块释义与术语说明：

| 文档 | 内容 |
|---|---|
| [项目总览 README](../README.md) | 开源仓库入口：两个子系统介绍、环境准备、外部文件挂载、快速启动 |
| [工作区地图 WORKSPACE_MAP.md](WORKSPACE_MAP.md) | 开源仓库目录树、核心模块职责、模块间依赖、外部权重/数据挂载位置 |
| [术语表 GLOSSARY.md](GLOSSARY.md) | 游戏规则、Rust 引擎/obs、PIMC、v8 双通道编码/训练、SV AiRENA、Vision v1–v3 术语 |
| [svwb-v6 框架说明](../svwb-v6/README_WORKSPACE.md) | v8 训练/搜索/评测/天梯桥接/前端模块说明与常用命令 |
| [svwb-live-assist 实时助手说明](../svwb-live-assist/README.md) | Vision v3 视觉链路、采集方式、环境变量、状态机与已知边界 |

> 本仓库仅包含框架源码与基础前端；预训练权重、游戏卡图/数据、第三方 Rust 引擎二进制需按 [README](../README.md) 的「环境准备与外部文件挂载」自行准备。