# 重点文献与借鉴

[研究笔记首页](README.md) · [V2 设计](multifarm_v2.md) · [研究决策](decisions.md)

**本页整理与当前设计直接相关的阅读。正文已核内容、摘要级信息和项目自己的推断分别注明。补充材料、完整复现及查新仍有缺口。**

## 1　Qiao 等的多风场关系建模

**Weather regime adaptive multi-relation dependence modeling for joint scenario generation in wind farm clusters**

Kuanlong Qiao 等，Sustainable Energy Technologies and Assessments 95 (2026)，105574。[论文 DOI](https://doi.org/10.1016/j.seta.2026.105574)

**阅读状态**　已查看用户提供的 10 页正文。本页主要依据第 3–4 页。Appendix A.1–A.4 与 Appendix B 尚未取得并核实，不能声称已完成方法复现。

作者关注不同天气条件下，风场之间的关系及其作用会变化。其框架按天气激活多个关系图，用关系分支估计功率中心，再对残差进行概率耦合。正文说明，被激活的图集在 24 个时效之间共享，同时按小时构造天气条件下的残差边际和 t-copula。

对本项目最有用的启发是，场间关系可以成为由天气决定的模型条件，而且中心预测和随机依赖的作用应分别说明。V2 进一步提出用同次 ENS 成员构造跨风场、跨小时的关系，送入联合扩散的注意力。

这一步是我们的设计提案。正文无法证明它优于原论文，也不足以判断该论文完整实现是否没有跨时依赖。补充材料缺失时，避免用未经核实的实现细节作优越性论据。

## 2　集合成员应怎样进入网络

**Postprocessing of Ensemble Weather Forecasts Using Permutation-invariant Neural Networks**

Kevin Höhlein、Benedikt Schulz、Rüdiger Westermann、Sebastian Lerch。[arXiv:2309.04452](https://arxiv.org/abs/2309.04452) · [期刊 DOI](https://doi.org/10.1175/AIES-D-23-0070.1)

**阅读状态**　本次核对题名、作者与摘要。尚未形成全文逐节笔记。

摘要讨论将预报集合视为无序成员集合，以置换不变的网络学习概率后处理，并用置换分析了解网络关注的信息。案例涉及温度与阵风。它支持把成员级输入与早期汇总统计的取舍当成一个可检验问题。

V2 中，共享卷积对成员重排具有等变性，成员一起换顺序时隐藏表示也相应换顺序。之后对称池化得到不变的局部条件。跨场同成员配对则单独处理，只有所有场站同步重编号才保持关系不变。

对成员轨迹使用两层膨胀卷积、均值与标准差池化，以及具体维度，均来自本项目的初稿取舍。该论文没有证明这些配置最适合风电。

## 3　为什么把小时分布与场景排序分开

**Uncertainty Quantification in Complex Simulation Models Using Ensemble Copula Coupling**

Roman Schefzik、Thordis L. Thorarinsdottir、Tilmann Gneiting。[arXiv:1302.7149](https://arxiv.org/abs/1302.7149)

**阅读状态**　本次核对论文书目与摘要，当前笔记聚焦 ECC 的边际与依赖组织思想。

多变量预报需要同时处理单个变量的概率分布与变量之间的依赖。ECC 提供把边际后处理与集合依赖结构结合起来的思路。

本项目据此强调固定每个小时的样本值，只改变样本如何组成轨迹，才能单独考察排序的价值。该思路已经在 [A50 模板实验](../data/ens_pairing_v1/README.md)和[第四格实验](../data/a50_base_ranks/README.md)中得到落实。

V2 的秩相关注意力偏置是一种软条件。它不会强制生成轨迹复制 ENS 的排序，也不能因为使用了秩就视为 ECC 的直接实现。

## 4　联合生成作为后处理方向

**Generative machine learning methods for multivariate ensemble post-processing**

[arXiv:2211.01345](https://arxiv.org/abs/2211.01345)

**阅读状态**　本次核对书目和摘要。具体网络、损失、数据与复现实验尚未整理成全文笔记。

这篇工作是理解多变量集合后处理和生成模型的相关背景。当前保留为阅读入口。V2 的风电架构、参数与推进门槛均不以它作为已经验证的依据。

## 5　文献与项目假设的对应关系

| 已有思路 | 项目已经做过或正在提出什么 | 当前证据 |
|---|---|---|
| 天气状态影响场间关系 | 用天气条件组织多场联合生成 | Qiao 正文提供参考，项目尚无多场实验 |
| 成员共享编码与对称聚合 | 先编码单场天气路径，再压缩为局部条件 | 相关文献与合成不变性检查，真实收益未知 |
| 边际与依赖分别处理 | A50＋HIST、A50＋BASE 等对照 | 已有单场开发结果 |
| 生成模型处理联合分布 | 生成 24 小时 × 多场的完整功率表 | V2 设计待实现 |
| 共享计算单元 | LOOP 后续作为参数和耗时的候选 | 现有两轮单场结果未建立稳定优势 |

目前不能据此声称“首次”“最优”或“更有论文潜力”已经获得证据。完成查新、可比实验和独立确认后，再决定论文贡献如何表述。早期讨论中的其他题名和会议归属尚未逐一复核，因此本页没有将它们直接列入正式参考清单。

