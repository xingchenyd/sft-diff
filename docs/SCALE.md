# Qwen3-4B、8B 逐模块回放与 32B 分词预检

[完整记录与逐位置系数](data/scale-audit.json) · [复现脚本](../experiments/audit_scale.py) · [输入对话](../experiments/v03_results/a_input.jsonl)

同一条订会议室的对话有 209 个输入词元。第一组只监督助手，第二组额外监督能完整归属于外部观测的 117 个词元。两组都屏蔽了跨越 JSON 与模板的混合词元。比较采用标准因果交叉熵和有效目标等权，模型参数保持不变。

| 检查点 | 实际使用的部分 | 有效目标 | 终答正文的损失系数和 |
| --- | --- | ---: | ---: |
| [Qwen3-0.6B](MULTI_TURN_TOOLCALL_AUDIT.md) | v0.3 固定权重回放 | 40 → 157 | 37.50% → 9.55% |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | 36 层完整前向，原生损失反传到 logits | 40 → 157 | 37.50% → 9.55% |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | 36 层完整前向，原生损失反传到 logits | 40 → 157 | 37.50% → 9.55% |
| [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) | 分词器、模板与标签预检 | 40 → 157 | 未测权重 |

三份分词器和模板文件的 SHA-256 一致，因此这些预检只能说明同一格式在三个模型包中的行为一致。不能据此推断不同分词器家族的兼容性。

4B 上两份标签的平均损失分别为 5.65716 和 2.01807。8B 上分别为 6.23944 和 2.25150。两种模型上平均损失降低的同时，最终回答分到的权重都大幅下降。两组的有效目标均全部可测。实测与按目标数计算的系数最大绝对误差为 1.71 × 10⁻⁹ 以内。归一化由目标数决定，模型变大后得到相同权重比例符合预期。这个实验检验加载、标签对齐和反传测量，不评价模型的回答质量或训练后的工具使用能力。

[8B 逐词报告](https://xingchenyd.github.io/sft-diff/example/booking-8b/report.html) · [4B 逐词报告](https://xingchenyd.github.io/sft-diff/example/booking/report.html)

独立使用命令行重复运行 8B 后，两个配置的损失与 197 个有效位置的系数全部与上面的实验脚本一致。

## 如何阅读首页的 209 个位置

每条竖线对应输入中的一个位置。线长按该位置真实词元的负对数概率（NLL，以自然对数计算）的平方根归一化，最短线保留可见高度。首位没有上一个位置的预测，记录为 null。亮线表示该词元参与损失计算，灰线表示被屏蔽。悬停或用方向键可查看 NLL 和损失系数。两种配置使用完全相同的输入和模型，逐位置的 NLL 必须一致。脚本还会核对亮线位置的平均 NLL 与模型原生损失是否相符。

## 用较少内存测量

`compare` 和 `record` 新增 `--stream-weights`，适用于本地、未量化的 Qwen3 与 Llama 文本检查点。程序用元设备建立结构，按模块从 safetensors 取出权重，转成 CPU FP32 后计算。模块退出立即释放参数，输出层只保留原生损失所需的 logits 梯度。磁盘读取与格式转换会增加耗时。峰值还取决于最大矩阵、序列长度与词表大小，不能视为固定内存上限。此模式仅支持顺序执行，不支持参数梯度或训练更新。

8B 的单个词表矩阵有 151,936 × 4,096 个元素，全部转成 FP32 需要约 2.32 GiB。输入端只取实际用到的行，输出端每次至多将 4,096 行转成 FP32，单块最多 64 MiB。仍会生成完整 logits。64 MiB 仅指单块投影权重，不含映射的文件、隐藏层、激活、输出或梯度。

从仓库根目录执行下面的命令。首次带 `--include-8b` 下载约 24.5 GB，省略该参数则下载 4B 权重及三个分词器，约 8.1 GB。已准备本地目录时去掉 `--download`。脚本要求 4B 的三个分片、所选 8B 的五个分片分别通过 SHA-256 校验。

```sh
python -m pip install -e . "transformers==4.57.3"
python experiments/audit_scale.py --models ./out/models --download --include-8b --out out/scale-audit.json
sft-diff compare --stream-weights --model ./out/models/Qwen3-4B --data experiments/v03_results/a_input.jsonl --a experiments/v03_results/config.json --b experiments/v03_results/config.json --labels-b experiments/v03_results/a_tool_supervised.jsonl --threads 2 --out out/booking-4b
sft-diff compare --stream-weights --model ./out/models/Qwen3-8B --data experiments/v03_results/a_input.jsonl --a experiments/v03_results/config.json --b experiments/v03_results/config.json --labels-b experiments/v03_results/a_tool_supervised.jsonl --threads 2 --out out/booking-8b
```

发布记录使用 Python 3.10.20、Torch 2.12.0+cpu、Transformers 4.57.3 和两个计算线程。另有[小型双架构回归测试](../tests/test_streaming.py)，核对常驻和逐模块模式的完整测量输出、重复运行、分片缺失以及参数释放。真实训练器的分母单独见 [Trainer 对照](TRAINER_CHECK.md)。
