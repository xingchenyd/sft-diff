# SFT Diff

**逐词检查两份监督微调配置在同一批对话上教给模型什么。**

给 SFT Diff 一个 Hugging Face 模型、一份对话和两份配置，它会生成一份可离线打开的差异报告。报告把每个词元对训练损失的实际权重标回原文。升级对话模板、调整最大长度，或修改损失的平均方式后，都可以用它检查哪些样本受了影响。

[打开交互官网](https://xingchenyd.github.io/sft-diff/) · [下载 v0.5.0](https://github.com/xingchenyd/sft-diff/releases/tag/v0.5.0) · [实验复现手册](experiments/README.md) · [English technical design](DESIGN.md)

## v0.5.0 · 同一条对话，模型该预测工具返回的时段吗？

用户要订会议室。助手追问日期、调用日历工具，再从返回的时段中选出周一上午九点。两份配置让 Qwen3-4B 和 Qwen3-8B 各自读到完全相同的 209 个词元。把日历返回内容也计入损失后，训练目标从 40 增至 157，最终回答正文的权重从 **37.50% 降到 9.55%**。这条合成对话在两个完整检查点上各进行了两次前向和原生损失反传，未更新模型参数。[打开 8B 逐词对照报告](https://xingchenyd.github.io/sft-diff/example/booking-8b/report.html) · [打开 4B 逐词对照报告](https://xingchenyd.github.io/sft-diff/example/booking/report.html)

* [模型规模与逐模块加载](docs/SCALE.md) 支持本地 Qwen3、Llama 的 `--stream-weights`。4B 和 8B 已完整回放，32B 已核对分词器和标签。新版只读取输入用到的嵌入行，按 4,096 行分块计算全部输出分数。
* [训练策略检查](docs/POLICY.md) 用 `--policy` 选择九种检查阈值，用 `--lengths` 一次分词预览多个截断长度。
* [实际 Trainer 单步验证](docs/TRAINER_CHECK.md) 在固定的小型 Llama 上复现了短回答每词权重放大 25.67 倍，以及首位标签影响整批分母的现象。
* [多轮工具调用审计](docs/MULTI_TURN_TOOLCALL_AUDIT.md) 单独列出工具返回被监督、部分助手轮次丢失监督、结束符异常等情况。

<div>
<a href="https://xingchenyd.github.io/sft-diff/"><picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/xingchenyd/sft-diff/main/docs/media/supervision-replay.gif">
  <img src="docs/media/supervision-still.png" alt="同一条 Qwen 对话的实测回放。参与监督的词元从 12 个降到 8 个，Hello world! 三个正文词元的权重从 25% 增至 37.5%。点开可逐词检查。">
</picture></a>
</div>

*Prime-RL #2492 · Qwen3-0.6B · CPU FP32。动画重放公开样例的实测记录，官网可暂停并逐词查看。* [查看静态图](docs/media/supervision-still.png) · [原始测量 JSON](docs/data/prime-measurement.json)

[真实故障](#真实故障) / [本地试跑](#本地试跑) / [免权重预检](#先做一次免权重预检) / [使用自己的数据](#带上自己的模型和对话) / [接入数据整理器](#接入真实的数据整理器) / [公开基准](#公开基准) / [与 Token X-ray 的区别](#与-token-x-ray-的区别)

## 真实故障

用户输入 `Hi`，助手回答 `Hello world!`。模型实际读到的还有模板自动补上的助手角色名、换行和消息结束符。Prime-RL 的一次回归把本来只负责标识角色的词元也当成了训练目标。我们取上游测试里的这段对话，用修复前后的原版渲染器分别生成训练标签，再在同一个 Qwen3-0.6B 检查点上反向传播。[上游问题 #2492](https://github.com/PrimeIntellect-ai/prime-rl/issues/2492) · [渲染器修复 #33](https://github.com/PrimeIntellect-ai/renderers/pull/33) · [上游标签重放记录](experiments/prime_2492_evidence.json)

两个版本喂给模型的 **18 个输入词元逐个相同**。展开报告里的对话，从下面三行就能读出这次修复的具体含义。[直接打开这次 CLI 生成的 HTML 报告](https://xingchenyd.github.io/sft-diff/example/report.html) · [机器可读 JSON](docs/example/report.json)

| 位置（从零计） | 原文或模板里的词元 | 修复前的权重 | 修复后的权重 | 如何解释 |
| ---: | --- | ---: | ---: | --- |
| 7 | `assistant` | 1/12 | 0 | 角色名仍在输入里，修复后模型读得到它，但无需预测它 |
| 13 | `Hello` | 1/12 | 1/8 | 回答正文两次都参与训练，修复后这一词元的权重变大 |
| 16 | `<\|im_end\|>` | 1/12 | 1/8 | 模型仍需学习何时结束回复 |

四个移出监督的位置是 **6、7、8、17**，分别对应助手起始标记、角色名、角色后的换行和消息结尾的换行。其余八个目标保留，其中三个来自回答正文。于是 `Hello world!` 分到的监督权重从 **3/12（25%）变为 3/8（37.5%）**。这里的百分比指每个词元的损失以多大系数参与平均，不能拿它当作模型答对的概率。[逐词权重和输入位置](docs/data/showcase.json)

<details>
<summary>为什么单看平均 loss 容易误判？</summary>

上游在一组 50 步训练对照中发现，把容易预测的格式标记算进去会压低平均损失。这里单独重放上游测试对话，修前的平均损失是 5.91310，修后是 4.26523，变化方向恰好相反。两次平均所覆盖的目标集合已经变了，比较数值高低不足以判断标签是否正确。

我们依次切换旧、新、旧、新标签，保持模型参数固定。四次实测中，两份旧配置记录逐项一致，两份新配置也逐项一致。[四次反向传播记录](docs/data/prime-measurement.json) · [上游工作负载](https://github.com/PrimeIntellect-ai/prime-rl/pull/2471)

</details>

## 本地试跑

在 Python 3.10 或 3.11 环境执行。首次安装会下载 PyTorch 等依赖；示例使用本地初始化的小模型 `tiny`，无需下载检查点或申请 API 密钥。

```bash
git clone https://github.com/xingchenyd/sft-diff.git
cd sft-diff
python -m pip install -e .
sft-diff compare --model tiny --data examples/conversations.jsonl --a examples/header.json --b examples/baseline.json --out out/demo
```

打开 **`out/demo/report.html`**，展开 `short` 或 `long`。这个示例有两条对话，两条都会被标记为有变化。四个位置退出监督，另有十二个位置仍受监督但权重发生变化。取消勾选 *Show only changes and unresolved positions*，可以把没有变化的词元也显示出来。脚本或 CI 可以读取同目录的 `report.json`。[两条示例对话](examples/conversations.jsonl) · [配置 A](examples/header.json) · [配置 B](examples/baseline.json)

## 先做一次免权重预检

要在 CI 里执行项目自己的训练规则，可以先试下方用例。按演示配置有一条订单请求没留下训练目标，程序会先生成报告再返回 1。将配置换成 `examples/baseline.json` 即可看通过路径。长度预览只做对比，策略判定使用配置文件中的实际长度。

```bash
sft-diff preflight --model tiny --data examples/preflight-demo.jsonl --config examples/preflight-demo.json --policy examples/policy-assistant-only.json --lengths 8 12 32 --out out/policy
```

如果你最关心的是“我的回答还剩多少可以学”，可以先跑 `preflight`。这一命令只加载分词器和聊天模板；使用仓库内置的 `tiny` 时还可以离线运行。

```bash
sft-diff preflight --model tiny --data examples/preflight-demo.jsonl --config examples/preflight-demo.json --out out/preflight
```

示例里有一长一短两条订单咨询，右截断上限是 12 个词元。打开 `out/preflight/preflight.html`，展开 `long-request`，可以看到回答 “we can send the order on Monday” 落在了截断线之外。短请求保留 3 个训练目标，长请求保留 0 个。JSON 同时记录了原文位置、被监督的用户或系统正文、可识别的助手结束符状态。结束符无法对齐时，报告显示 `unobserved`。是否应该训练某段文本，取决于你想训练的任务。[打开这份预检报告](https://xingchenyd.github.io/sft-diff/example/preflight.html) · [两条演示对话](examples/preflight-demo.jsonl)

用自己的数据时，将 `--model` 换成 Hub 模型名或本地分词器目录，替换 `--data` 和 `--config`。捕获了实际训练标签时可加 `--labels`。预检可以数出有效位置；要知道改变批次平均方式后某个词的损失权重变了多少，需要用下面的 `compare` 重放包含该词的完整逻辑批次。

将 `--fail-on-zero-targets` 加到预检命令上，任意一条对话没有可预测目标时，进程会先写报告再返回 1。默认模式返回 0，便于检查后决定是否保留该样本。这个开关检查单份数据的覆盖情况；`compare --fail-on-change` 检查两份配置是否出现差异。

## 带上自己的模型和对话

**准备对话。** 将以下内容保存为 `my-dialogues.jsonl`。每行写一段完整对话，用唯一的 `id` 在两侧对齐。多轮对话按原顺序追加消息即可。

```json
{"id":"support-01","messages":[{"role":"user","content":"什么时候发货？"},{"role":"assistant","content":"周一发货。"}]}
```

**选一个值得检查的问题。** 例如，改为只训练助手正文以后，模型还会学习预测紧跟正文的结束符吗？将 [baseline.json](examples/baseline.json) 复制为 `my-config.json`，把 `mask` 从 `assistant_content_eos` 改为 `assistant_content`，其余项目保持一致。

**在真实模型上比较。** 以下命令使用与公开基准相同的 SmolLM2 检查点，首次运行会下载权重。也可以把 `--model` 换成本地模型目录并移除 `--revision`。打开 `out/my-diff/report.html`，看结束符一行的 `Stage` 和 A/B 两列。

```bash
sft-diff compare --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --data my-dialogues.jsonl --a examples/baseline.json --b my-config.json --out out/my-diff
```

用上面这条中文对话实际运行，报告列出 **9 处差异**。`<|im_end|>` 是唯一退出监督的词元，另外八个词元的权重都随之改变。换成自己的模板或回答后，可以同样展开报告，看是哪一行发生了变化。

<details>
<summary>配置参考 · 模板、截断、掩码和平均方式</summary>

| 配置 | 用途 |
| --- | --- |
| `mask` | `assistant_content` 选择助手正文，`assistant_content_eos` 也选择紧随其后的结束符，`assistant_header_eos` 额外选择角色头。`all` 选择全部可预测位置，`template_assistant` 采用模板原生的助手掩码（需要 Jinja 的 `generation` 块）。 |
| `assistant_prefix` | 使用 `assistant_header_eos` 时，前缀需与渲染结果完全一致。示例使用 ChatML 格式。 |
| `template_file` | 可选的 Jinja 模板，路径相对配置文件。省略时使用模型的对话模板。 |
| `max_length`、`truncation_side` | 控制长度上限及左、右截断（`left` / `right`）。报告保留截掉的位置。 |
| `batch_size`、`microbatch_size` | 指定一个逻辑批次有几条对话，以及拆成多大的小批次。每个逻辑批次单独计算损失。 |
| `normalization`、`loss_scale` | `token_mean` 按有效目标平均，`microbatch_mean` 让非空微批次等权，`unshifted_label_mean` 使用因果移位前的非忽略标签数作分母。`loss_scale` 对整个目标乘以正数。 |
| `measure_parameter_gradients` | 默认在模型输出的 logits 处结束反传。设为 `true` 时，还会记录每个逻辑批次的参数梯度 L2 范数。 |

跨越模板与原文边界的词元标记为 `mixed`。按正文选择的内置掩码只接纳完全落在正文之内的词元。要复现特定训练框架的选择，可以导入它实际产生的标签。

</details>

<details>
<summary>导入训练框架的真实标签</summary>

从数据整理器（collator）为每条对话导出 `id`、`input_ids` 和 `labels`，每行一条 JSON。去掉填充，保留因果移位前的标签。参与监督的位置填写该位置的 token ID，忽略的位置填 `-100`。将两个文件分别传给 `compare` 的 `--labels-a` 和 `--labels-b`；也可以只为一侧传入文件。

工具会逐条检查 ID 和长度。漏掉对话、重复 ID，或外部 `input_ids` 与实际渲染对不上都会报错。成功导入后，标签文件的 SHA-256 会写入报告。上面的 Qwen 回放两侧使用相同配置文件，唯一输入差异正是这两个真实标签文件。[修复前标签](experiments/prime_labels_before.jsonl) · [修复后标签](experiments/prime_labels_after.jsonl) · [完整复现命令](experiments/README.md#replay-real-model-losses)

</details>

<details>
<summary>跨环境对比和 CI 退出码</summary>

两个环境各自运行一次 `record`，再把两个 JSON 放在一起运行 `diff`。比较快照无需再次加载模型。两侧须具有相同的原始对话、顺序、分词器和检查点；本地检查点按权重文件的 SHA-256 核验。

```bash
sft-diff record --model tiny --data examples/conversations.jsonl --config examples/header.json --out out/before.json
sft-diff record --model tiny --data examples/conversations.jsonl --config examples/baseline.json --out out/after.json
sft-diff diff --a out/before.json --b out/after.json --out out/review
```

对 `compare` 或 `diff` 加 `--fail-on-change`，结果一致返回 0，确认存在差异返回 1，有无法辨识的证据返回 2。数值比较默认采用相对容差 `1e-5`、绝对容差 `0`，可分别通过 `--rtol` 和 `--atol` 修改。生成的快照和报告含对话原文，私有数据请在本地查看。

</details>

## 接入真实的数据整理器

数据整理器（collator）将长度不同的样本补齐成批次，并生成训练标签。`CollatorCapture` 调用你提供的整理器，取出实际批次中的 `input_ids`、`labels` 和 `attention_mask`。逐行核对来源和填充后，它把同一个批次对象交还给调用方，成功结束后将标签写入一个新 JSONL 文件。已有训练代码可以在一次单进程、单线程、有限样本的诊断中这样接入：

```python
from sftdiff.capture import CollatorCapture

with CollatorCapture("out/my-labels.jsonl") as capture:
    for ids, features in batches:  # 一行一个稳定 ID，features 是整理前的未填充样本
        batch = capture(collator, features, row_ids=ids)
```

仓库提供可运行的 TRL 0.24.0 示例，对照“整段都参与训练”和“只有最后一个助手回合参与训练”。后者包含这一回合的角色头。以下命令从仓库根目录运行，每次捕获请选择新的输出文件。

```bash
python -m pip install -e ".[trl]"
python examples/capture_trl.py --include-prompt --out out/trl-full.jsonl
python examples/capture_trl.py --out out/trl-completion.jsonl
sft-diff compare --model tiny --data examples/conversations.jsonl --a examples/baseline.json --b examples/baseline.json --labels-a out/trl-full.jsonl --labels-b out/trl-completion.jsonl --out out/trl-diff
```

这两条演示对话的实测结果是 **22 → 16** 个有效目标，**6 个**位置退出监督，**16 个**仍受监督的位置改变权重。另有 **2 个**序列首位仅原始标签不同，单独列为 `label_only`。[捕获后的完整对照报告](https://xingchenyd.github.io/sft-diff/example/trl/report.html)

用 `num_workers=0` 捕获一遍，提供可按行对应的独立对话。打包序列、行顺序无法证明、有效标签落在填充上等情况会报错。左填充后首个真实词元若受监督，去掉填充会改变它的预测前驱，捕获器会拒绝转换。可在 `preflight`、`record` 或 `compare` 中导入验证过的标签。捕获证明的是标签内容，生产训练器的损失归一化仍需要单独验证。[完整可运行示例](examples/capture_trl.py) · [TRL SFTTrainer](https://huggingface.co/docs/trl/v0.24.0/en/sft_trainer)

## 公开基准

只在一个已知故障上找出不同，无法判断检查器会不会误报。于是我们又取了 **No Robots 官方测试集的前 64 条真人对话**，在同一 SmolLM2-135M-Instruct 检查点上做三组对照。逻辑批次固定为 4 条，文本从右侧截断至 256 个词元，基准配置共留下 **6,444 个训练目标**。[数据集](https://huggingface.co/datasets/HuggingFaceH4/no_robots) · [实验设置与复现命令](experiments/README.md#held-out-conversations)

| 相对于基准配置的改动 | 有变化的对话 | 测得的变化 |
| --- | ---: | --- |
| 换一种小批次拆法，继续让每个有效词元等权 | **0 / 64** | 没有误报。可比系数最大绝对差为 `4.39e-10` |
| 将助手角色头也计入监督 | **57 / 64** | 296 个新增目标，另有 6,444 个原有目标的权重改变 |
| 让每个非空小批次等权 | **57 / 64** | 监督位置完全相同，6,444 个原有目标的权重改变 |

第三组解释了为什么值得测量权重。把一段短回答和一段长回答分别放入两个小批次，各自求平均再等量合并，短回答里的每个词元就会分到更大份额。只对比标签文件，看不见这类变化。两组实验中均有 7 条对话在右截断后没有留下助手训练目标。

![Qwen 渲染器修复和 No Robots 留出对照的静态实测汇总](docs/data/results.svg)

四种配置都用有效标签数独立计算了预期系数，并与反传值逐项核对，最大绝对误差为 `3.64e-9`。公开基准使用绝对容差 `1e-7` 和相对容差 `1e-5`。它检验的是训练目标的变化，下游回答质量需要单独评测。[聚合数据与系数核验](docs/data/showcase.json)

我们还在同一批样本上单独验证了免权重预检。从右侧截断到 **128、256、512** 个词元时，有效目标为零的对话分别有 **11、7、2** 条，留下 **2,815、6,444、10,124** 个有效目标。每档的 64 条结果都通过独立的 ChatML 边界计数核对。256 上限时与反向传播实验的 6,444 个有效目标一致。发布文件只包含合计值。[预检基准数据](docs/data/preflight-benchmark.json) · [复现实验](experiments/README.md#tokenizer-only-truncation-benchmark)

## 与 Token X-ray 的区别

| 想解决的问题 | 适合使用 | 工具实际观察的对象 |
| --- | --- | --- |
| 我这套训练器怎样分配梯度？打包样本之间有没有泄漏？ | [Token X-ray](https://github.com/Kaushikdhola/token-xray/blob/main/xray/README.md) | 在用户的训练器、配置和数据整理器上运行专用探针模型和探针数据，检查训练栈的机制。 |
| 改了配置后，我这一批真实对话的哪段文字改变了训练权重？ | **SFT Diff** | 在固定检查点和原始对话上重放 A/B，按消息和字符位置给出逐词差异。可从生产数据整理器导入标签，保留两侧快照。 |

逐词分析梯度已有前作。SFT Diff 的贡献在于把**实际标签、原文位置、两次测量**放进同一份可复查的报告。它沿着「模板渲染 → 分词 → 截断 → 监督标签 → 反向传播」保留证据。报告中的 `supervision` 表示一个位置进入或退出训练目标，`weight` 表示位置仍在、损失系数改变，`unresolved` 表示该处的信号不足以判定。[测量方法与相关项目](DESIGN.md)

**v0.4 的适用范围。** 预检支持快速分词器、文本对话和能与原生模板逐字对齐的结构化工具调用。主程序测量单设备 CPU、FP32、未打包的标准因果语言模型交叉熵。测量期间参数固定。多模态、样本打包、多卡通信和自定义融合损失仍超出范围。独立的 Trainer 实验做了真实单步更新。完全饱和或无法观测的目标会保留未知状态。

**CI 如何处理首位标签？** 首个保留位置没有前驱，原始标签变化单列为 `label_only`。默认按有效目标平均时，单独的首位差异不会让检查失败。如果训练器在移位前统计分母，改用 `unshifted_label_mean`。此时后续位置权重变化会触发 `--fail-on-change`。参见[首位和左截断回归](tests/test_effective.py)与[真实训练器对照](docs/TRAINER_CHECK.md)。

## 开发与许可

从仓库根目录运行 `python -m unittest discover -s tests -v`。要报告一个可复现的训练差异，请附上公开或脱敏的最小对话、固定模型版本和两份配置。[提交 issue](https://github.com/xingchenyd/sft-diff/issues) · [实验代码](experiments/)

项目代码以 [MIT](LICENSE) 发布。模型和实验数据遵循各自的许可证；仓库仅分发 No Robots 的聚合测量，原始对话由复现脚本从作者发布的固定版本读取。[数据版本与许可](https://huggingface.co/datasets/HuggingFaceH4/no_robots/tree/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b)
