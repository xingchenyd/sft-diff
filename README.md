# SFT Diff

**同一段对话，换了微调配置，模型究竟还在学同样的词吗？**

SFT Diff 在你的 Hugging Face 因果语言模型上重放两份监督微调配置，把真实反向传播测得的损失系数对应回原始对话。你可以看到一段文字被模板加入、被截断、被屏蔽，还是仍然参与训练但权重已经改变。

[交互官网](https://xingchenyd.github.io/sft-diff/) · [实测数据](docs/data/showcase.json) · [English technical design](DESIGN.md) · [复现实验](experiments/README.md) · [MIT](LICENSE)

![上游修复前后可训练词元与正文权重，以及公开留出对话的三种对照结果](docs/data/results.svg)

## 一个实际出过的问题

Prime Intellect 在 [prime-rl #2492](https://github.com/PrimeIntellect-ai/prime-rl/issues/2492) 发现，模板自动生成的助手角色标记也被训练器当成模型要学习的答案。它们很容易预测，加入平均值就能让 loss 下降。我们重跑了 [Renderers PR #33](https://github.com/PrimeIntellect-ai/renderers/pull/33) 修复前后的原始代码，再把两版导出的标签交给 SFT Diff。

| 同一条 `Hi → Hello world!` | 修复前 | 修复后 |
| --- | ---: | ---: |
| 输入 token 数 | 18 | 18 |
| 实际受监督的位置 | 12 | 8 |
| 正文 `Hello world!` 的三个词元占总损失的实测份额 | 25.0% | 37.5% |
| Qwen3-0.6B 实测平均 loss | 5.91310 | 4.26523 |

两个渲染器生成的 **18 个 token ID 逐个一致**。变化只发生在第 6、7、8、17 位（从零计数）：助手起始标记、角色名、角色后的换行、消息末尾的换行。结束标记仍然受监督。分析时须将模板插入的思考标记和结束符与原始回答正文区分。作者在另一套较大的工作负载上报告过每条 **47 → 40** 个监督词元，那是上游数据；这里的 **12 → 8** 来自公开回归样例。[上游渲染器运行记录](experiments/prime_2492_evidence.json) · [本仓库实测曲线与逐词系数](docs/data/showcase.json)

**这条样例的 loss 方向和上游汇总现象相反。** 按本次两个平均值反算，修复前额外纳入的四个模板词元平均损失约为 9.21；去掉它们会降低本例的平均值。监督目标是否正确取决于哪些位置应该被训练。按“修前 → 修后 → 修前 → 修后”连续运行，两个状态的记录分别逐字段一致，没有更新任何参数。[完整反传记录与独立系数校验](docs/data/prime-measurement.json)

## 两分钟跑通本地示例

从仓库根目录执行。Python 3.10 或 3.11 均可；首次安装 PyTorch 需要下载依赖。离线示例只使用本地初始化的微型模型，安装完毕后无需账号、密钥或模型下载。

```bash
git clone https://github.com/xingchenyd/sft-diff.git
cd sft-diff
python -m pip install -e .
sft-diff compare --model tiny --data examples/conversations.jsonl --a examples/header.json --b examples/baseline.json --out out/demo
```

打开 **`out/demo/report.html`**，展开任一对话，逐项查看原文、来源、差异阶段和 A/B 的实际系数。同目录的 `report.json` 保留全部词元、模型版本、两侧有效目标数、未知状态和每个逻辑批次的结果。

## 带上自己的模型和对话

**1. 准备 JSONL。** 每行一段对话，使用稳定且唯一的 `id`。文本内容允许多轮、重复用词及 Unicode 字符。

```json
{"id":"support-01","messages":[{"role":"user","content":"什么时候发货？"},{"role":"assistant","content":"周一发货。"}]}
```

**2. 复制两份配置，改动一个条件。** 起点是 [baseline.json](examples/baseline.json)。例如保持每个词元等权，先把 `microbatch_size` 从 2 改成 1 做负对照；再把 `normalization` 改成 `microbatch_mean`，观察不同长度回答的权重是否变化。两种平均方式都可以是有意的设计。

| 配置项 | 第一版支持 |
| --- | --- |
| `mask` | 助手正文 `assistant_content`、正文及紧邻结束标记 `assistant_content_eos`、显式角色头及正文和结束标记 `assistant_header_eos`、全部可预测词元 `all`、模板自带的 `template_assistant` |
| `assistant_prefix` | 使用显式角色头策略时填写与模板完全相同的前缀。示例前缀适用于示例 ChatML 模板；其他模型请查看其模板。 |
| `template_file` | 可选的本地 Jinja 模板，路径相对配置文件；省略时使用模型自带模板。 |
| `batch_size` / `microbatch_size` | 前者决定一次逻辑更新包含的记录，后者决定如何拆分。每个逻辑批次独立归一化。 |
| `max_length` / `truncation_side` | 令牌上限及 `left` 或 `right`，截掉的位置保留在报告里。 |
| `normalization` / `loss_scale` | `token_mean` 或 `microbatch_mean`，以及整个目标的正数乘数。 |
| `measure_parameter_gradients` | 默认 `false`，在真实 logits 处结束反向传播；开启后额外测量参数梯度 L2 范数。 |

**3. 指向检查点。** 支持本地模型目录或 Hugging Face Hub ID。检查点须有快速分词器、可用的对话模板，并支持标准的因果语言模型交叉熵。对于 Hub 模型，建议固定提交。以下命令使用我们基准的真实预训练模型。

如果一个词元同时包含模板字符和回答原文，报告会标记为 `mixed`。按正文选取的内置掩码只选完全位于正文中的词元。需要与生产管线严格一致时，使用模板原生掩码或下一步的真实标签导入。

```bash
sft-diff compare --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --data my-dialogues.jsonl --a examples/baseline.json --b my-config.json --out out/my-diff
```

**4. 导入生产管线自己的标签（可选）。** 从数据整理器导出每条原始记录去掉 padding 后、尚未执行因果移位的 `input_ids` 和 `labels`，然后传入 `--labels-a` 或 `--labels-b`。格式示例是 `{"id":"support-01","input_ids":[1,5,8],"labels":[-100,-100,8]}`。示例数字只说明格式，实际文件必须和模型渲染后的 ID 逐一相同。工具会拒绝行缺失、重复、长度或 ID 不符的输入。报告记录标签文件的 SHA-256。[项目实际导入的修前标签](experiments/prime_labels_before.jsonl) · [修后标签](experiments/prime_labels_after.jsonl)

**在不同环境记录再比较**时，两次 `record` 分别在相应环境执行，使用同一批对话和同一固定版本的检查点。

```bash
sft-diff record --model tiny --data examples/conversations.jsonl --config examples/header.json --out out/before.json
sft-diff record --model tiny --data examples/conversations.jsonl --config examples/baseline.json --out out/after.json
sft-diff diff --a out/before.json --b out/after.json --out out/review
```

`compare` 与 `diff` 支持 `--fail-on-change`。比较完成后，相同返回 0，发现明确差异返回 1，存在未辨识证据返回 2。默认相对容差为 `1e-5`，绝对容差为零，可用 `--rtol` 和 `--atol` 修改。快照比较会检查原始对话、分词器指纹和固定检查点；本地权重使用文件 SHA-256。报告与快照都包含原始文本，适合留在用户自己的机器上。

## 公开 benchmark

使用 **HuggingFaceH4/no_robots 官方 test 划分的前 64 条对话**，在预训练 **SmolLM2-135M-Instruct** 上重放。固定数据顺序和检查点，CPU FP32，右截断到 256 token，逻辑批为 4；基准配置实际有 **6,444** 个训练目标。下表对比同一固定参考配置。

| 比较 | 有变化的对话 | 有变化的词元 | 检查器读到了什么 |
| --- | ---: | ---: | --- |
| 保持词元等权，只换微批拆法 | 0 / 64 | 0 | 可比系数最大绝对差约 `4.39e-10` |
| 把助手角色头也计入监督 | 57 / 64 | 6,740 | 296 个词元新进入监督，6,444 个原有目标的系数也发生变化 |
| 改为每个非空微批等权 | 57 / 64 | 6,444 | 监督位置相同，变化发生在数值权重上 |

另外 7 条在右截断后没有留下可学习的回答词元，因此不会表现出这两类变化。公开 benchmark 预设的绝对容差为 `1e-7`，相对容差为 `1e-5`。

四种配置的可测位置还与独立按有效标签数量计算的系数对照，最大绝对误差约 **3.64e-9**。这组数据衡量的是监督差异检测，不衡量模型答题能力。这里只公开聚合结果，原始对话由复现脚本从数据作者发布的固定版本读取。[数据集及许可证](https://huggingface.co/datasets/HuggingFaceH4/no_robots) · [逐配置核验记录](docs/data/showcase.json) · [复现步骤](experiments/README.md)

## 和 Token X-ray 有什么区别？

| | Token X-ray | SFT Diff v0.1 |
| --- | --- | --- |
| 主要问题 | 这套训练栈给专门设计的探针分配了怎样的梯度？ | 同一批原始对话，在 A/B 两种方案下究竟改变了哪段监督？ |
| 输入 | 用户训练器、配置和数据整理器，配套探针模型与探针数据 | 用户检查点、原始对话、两份显式配置，可导入整理器真实标签 |
| 结果 | 训练栈机制诊断，含打包泄漏及多种训练目标 | 可定位到消息与文字区间的差异、本地 HTML、JSON、可携带的 A/B 快照 |

测量逐词梯度权重已经有前作。项目贡献是把实际标签、原文位置和数值测量连成可复跑的比较流程。第一版专注单设备 CPU、FP32、未打包的文本 SFT。某些自定义融合损失、多卡通信、优化器更新及完全饱和的梯度无法用这条路径推断。一个词的损失系数也不足以说明它对训练后能力的贡献。[Token X-ray](https://github.com/Kaushikdhola/token-xray/blob/main/xray/README.md) · [测量方法、边界与相关项目](DESIGN.md)

## 参与和验证

```bash
python -m unittest discover -s tests -v
```

欢迎用公开或脱敏的一小段对话、固定模型版本和两份配置提 issue。最有帮助的贡献是可重放的训练差异、含参考标签的模板样例，或为一种新训练后端补上可验证的梯度测量。项目代码使用 MIT；外部模型、数据和上游实现遵循各自的许可。
