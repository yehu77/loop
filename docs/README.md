# 文档首页

[返回仓库首页](../README.md) · [全部实验与结论](experiments/README.md)

## 研究笔记

[研究笔记首页](research/README.md) 记录当前状态和阅读顺序。当前先整理笔记，多风场 V2 停留在设计讨论，MF00 尚未启动。

| 内容 | 入口 |
|---|---|
| 研究演变、主要数字与解释边界 | [研究进展与证据](research/progress.md) |
| 已读论文、借鉴与待核部分 | [重点文献与借鉴](research/reading_notes.md) |
| 新任务、输入、架构和算法 | [多风场 V2 设计稿](research/multifarm_v2.md) |
| 已明确的方向、候选配置和未解问题 | [研究决策与待解问题](research/decisions.md) |

## 日常使用

- [快速上手](guide/quickstart.md)：环境、CPU 检查、GPU 检查、命令入口。
- [代码地图](guide/code-map.md)：按数据流定位文件，不必逐个翻脚本。
- [复现说明](guide/reproduction.md)：读取旧结果、独立重评、正常恢复和源码冻结。
- [整理原则](guide/organization.md)：目录约定、开源参考、本次整理的边界。
- [贡献说明](../CONTRIBUTING.md)：新增实验与日常代码改动。

## 数据与评价约定

| 文档 | 内容 |
|---|---|
| [候选数据审计](data_audit.md) | 本地副本、缺失与对齐证据 |
| [原始数据协议](data_protocol.md) | Zone 选择、发布时间、547/71/90 切分 |
| [共同历史协议](history_information_v1.md) | 一小时延迟假设、545/57/89 共同窗口 |
| [概率评分定义](metrics.md) | CRPS、ES、VS、覆盖率和宽度 |
| [训练协议 v2](training_protocol_v2.md) | 延迟 EMA、共同初始化与固定终点评价 |

## 查实验结果

统一使用[实验目录](experiments/README.md)，其中每项都链接到报告、冻结配置、归档证据和本地运行路径。

历史报告中的“下一阶段未开始”等语句描述的是**写作当时**的状态，保留为历史记录。当前研究状态见研究笔记，已完成实验的索引见实验目录。不要从某份旧报告的进度段推断后续实验仍未完成。

71 日原始任务、57 日共同历史窗口及 364 日 Berry Burn 是不同评价面板。单种子和三种子的证据也需分别阅读。

## 原始工程验收与早期协议

- [最初的合成数据 / RTX 2060 验收](acceptance.md)
- [真实数据连接验收](real_data_acceptance.md)
- [v2 seed-42 架构对照](architecture_v2_s42.md)
- [v2 三种子实施协议](architecture_v2_multiseed_protocol.md)

验收数字属于各报告注明的环境和执行日期，不代表每次文档整理都重新运行了 GPU 测试。

## 归档目录怎么读

| 目录 | 保存内容 |
|---|---|
| `docs/research/` | 研究主线、文献、设计讨论和待解问题 |
| `docs/data/` | 数据审计、共同窗口、来源清单 |
| `docs/pilots/` | BASE pilot、EMA 和早期架构对照 |
| `docs/diagnostics/` | R01–R04 的验收与结果 |
| `docs/experiments/` | 历史实验、校正器实验及统一导航 |
| `configs/` | 数据、训练、评价和源码身份的冻结设置 |
| `outputs/`（本地） | 完整数据包、检查点、场景、日志和短程验收 |

先读报告，再按需进入对应归档；无需从数百个 JSON/CSV 中寻找实验入口。

