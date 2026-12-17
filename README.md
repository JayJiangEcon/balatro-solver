# Balatro Solver · 小丑牌金注求解器

**同一套 U33550 权重，15 副牌组等权，金注整局胜率从 62.08% 提高到 67.50%。**

在同一批 2,880 个标准开局中，直接用网络决策赢了 1,788 局，加入选择性搜索和收尾策略后赢了 1,944 局。原本会输的局里有 **225 局翻赢**，同时有 69 局从赢变输。合计**净多赢 156 局，提升 5.42 个百分点**。15 副牌组各自的净胜局都增加了。

> **初步结果，仍会继续优化。** 这些是模拟器中的配对开发实验，策略设计和筛选用过开发数据。独立封存评测尚未完成。这里没有宣称超过顶尖人类或公开排行榜。

**English.** On 2,880 matched Gold Stake starts, evenly split across all 15 decks, selective search raised the observed win rate of a frozen U33550 policy from 62.08% to 67.50%. These are preliminary development results. See the [paired outcomes](results/paired.csv), [evaluation notes](results/README.md) and [setup guide](docs/RUN.md).

## 相同开局，逐步增加搜索

每个版本都从头打完同一批牌局。每副牌 192 局，打过第 8 底注的 Boss 才计胜。表中增幅都相对第一行。

| 策略 | 主要变化 | 胜局 / 2,880 | 胜率 | 增幅 |
| --- | --- | ---: | ---: | ---: |
| `raw` | 直接使用公开 U33550 网络 | 1,788 | 62.08% | — |
| `two` | 补上末手和倒数第二手的局面搜索 | 1,839 | 63.85% | +1.77 个百分点 |
| `B` | 风险筛查、出弃牌推演、复制与收益选择 | 1,903 | 66.08% | +3.99 个百分点 |
| `D` | 扩大候选范围，结合过盲机会和后续价值 | 1,933 | 67.12% | +5.03 个百分点 |
| **`D-finish`** | **再检查弃牌、道具和出售后的收尾路线** | **1,944** | **67.50%** | **+5.42 个百分点** |

默认运行 `D-finish`。它在上表这批完整对照中胜局最多。我们也公开了后续的 `E`、`E-review`、`F` 和 `G`。最后一批七种策略共同完成了 360 个开局，D 和 E 各 250 胜，F 和 G 分别 247、245 胜。样本还小，这批数据也没有包含 D-finish。

在另外两批金注开局上，**D** 将红牌组从 66.84% 提高到 **71.53%**（2,880 局），蓝牌组从 79.65% 提高到 **82.71%**（1,440 局）。两组单独统计，均未计入上表。

[逐牌组成绩与统计口径](results/README.md) · [逐局胜负](results/paired.csv) · [批次校验记录](results/blocks.csv)

## 在上游模型上增加了什么

[WalterSumbon 的 balatro-ai](https://github.com/WalterSumbon/balatro-ai/tree/v0.3.1) 提供了 U33550 网络、观测和动作接口。[TylerFlar 的 Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/v1.3.0) 提供了 Rust 游戏环境。我们保留网络权重，在它给出动作后增加了一层决策程序。

1. **把搜索用在容易输的地方。** 网络先照常选择动作。轻量风险模型利用剩余手数、弃牌次数、当前进度、资金和网络记忆等信息，决定哪些局面值得多算。
2. **比较出这一手之后还能做什么。** 候选既有当前分数高的出法，也有保留关键牌、改变弃牌或后续继续追某种牌型的方案。给备选方案分配相同的假想抽牌，再用另一批抽样复查。除了过当前盲注，还看过盲后的整局价值。
3. **找出可能被忽略的收尾路线。** 例如只剩一手、网络准备弃牌，手里却已有过盲组合。程序会比较直接出牌和继续弃牌。如果手牌本身不够，还会检查使用道具、出售和出牌的组合。在主对照里，增加这层检查相对 D 翻赢 17 局、翻输 6 局。
4. **利用局面中可以公开观察的线索。** 处理死神的复制目标、暗牌的可能范围、牌序和小丑牌位置。在琥珀橡果下，用已发生的计分信息缩小排列范围。搜索由公开视图重建模拟分支，真实开局种子留在环境里。
5. **让批量算分更便宜。** 在 Jackdaw 上增加 [Rust 快速预览](native/bridge.rs)，一次处理整组已选好的出牌组合。只在临时预览副本上提前结束算分，正式动作走完整结算。另有批量推理、显存复用与可选 CUDA Graph 路径。

这些收益有计算成本。原实验中，批量打完 120 局平均耗时约为直接决策 8.8 秒、D-finish 111.3 秒。这里记录的是原机器上的历史批次时间，单局命令行运行时间会有较大差异。

## 使用

**只核对成绩**需要 Python 标准库，可以在没有模型、Rust 环境或显卡的机器上运行。

```bash
python tools/verify_results.py --panel main --by-deck
python tools/verify_results.py
```

**运行策略**需要从上游取得原始模型和模拟器。按[安装与运行说明](docs/RUN.md)准备环境后，可在一个新开局上比较两种决策方式。

```bash
uv run --python 3.12 python solve.py --deck red --seed PUBLIC01 --policy raw
uv run --python 3.12 python solve.py --deck red --seed PUBLIC01 --policy D-finish
```

如需了解候选如何生成、何时改选、哪些代码负责快速算分，请看[算法与实现](docs/METHOD.md)。下一步希望减少搜索引入的翻输，改进成长与当前过盲的权衡，并用新的封存开局验证收益。

## 致谢与许可

感谢 **夏寒（[WalterSumbon](https://github.com/WalterSumbon/balatro-ai/tree/v0.3.1)）** 公开训练好的策略与接口，让我们能从一个很强的起点研究推理期搜索。感谢 **[Tyler Flar](https://github.com/TylerFlar/jackdaw-balatro/tree/v1.3.0)** 开源 Jackdaw，让大量同开局比较和逐步重放成为可能。

本项目新增代码采用 [MIT 许可](LICENSE)，保留 [Jackdaw 的 MIT 声明](native/LICENSE-Jackdaw)。模型权重、上游参考实现及游戏资源均未随仓库分发。上游材料各自适用原作者的条款。本项目为独立研究工具。
