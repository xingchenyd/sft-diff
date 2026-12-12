# 按训练目标设置预检规则

SFT Diff v0.4.0 可以在训练前回答两个问题。按当前配置，哪些对话违反了团队的训练要求？如果调整截断长度，能多保留多少训练目标？

预检只加载分词器和对话模板。它检查标签能否用于下一词元预测，首个保留词元没有前驱，始终排除在有效目标之外。每个目标在损失中的实际权重需要用 `compare` 测量。

## 先看一次被拦下的任务

在仓库根目录安装项目后，运行以下命令。内置的 `tiny` 分词器支持离线运行。

```bash
sft-diff preflight --model tiny --data examples/preflight-demo.jsonl --config examples/preflight-demo.json --policy examples/policy-assistant-only.json --lengths 8 12 32 --out out/policy
```

[两条订单对话](../examples/preflight-demo.jsonl)使用[右截断配置](../examples/preflight-demo.json)，长度上限为 12。短问题保留 3 个有效目标，长问题的回答全部被截掉。零目标比例是 1/2，高于[示例策略](../examples/policy-assistant-only.json)允许的 0。命令将结果写入 `out/policy/preflight.html` 和 `out/policy/preflight.json` 后返回 **1**。展开 `long-request` 即可找到丢失的原文。

| 长度上限 | 被截断的对话 | 零目标对话 | 有效目标总数 |
| ---: | ---: | ---: | ---: |
| 8 | 2 / 2 | 1 / 2 | 2 |
| 12 | 1 / 2 | 1 / 2 | 3 |
| 32 | 0 / 2 | 0 / 2 | 11 |

只改为[上限 256 的配置](../examples/baseline.json)再运行一次，两条对话都完整保留，合计 11 个有效目标，命令返回 **0**。

```bash
sft-diff preflight --model tiny --data examples/preflight-demo.jsonl --config examples/baseline.json --policy examples/policy-assistant-only.json --lengths 8 12 32 --out out/policy-pass
```

## 选择符合训练意图的规则

训练所有助手轮次，并要求模型学习结束符时，可以从 [policy-assistant-only.json](../examples/policy-assistant-only.json) 开始。只训练最后一轮时，前几轮保留在上下文中但没有标签通常符合预期。[policy-last-turn.json](../examples/policy-last-turn.json) 允许这种做法，同时检查零目标、提示词和工具观测。它没有验证被选中的一定是最后一轮，实际位置需要查看报告。两份策略都只检查结果，不会改写训练标签。

项目也可使用自定义策略。例如，下面的 `policy.json` 允许最多 2% 的对话没有有效目标，并禁止将用户或系统正文、工具观测当作预测目标。100 条对话中有 2 条零目标时通过，3 条时拦下。

```json
{
  "max_zero_target_ratio": 0.02,
  "max_supervised_prompt_targets": 0,
  "max_supervised_tool_response_targets": 0
}
```

所有上限都包含边界，**省略的规则不参与判定**。比率按本次输入的全部对话计算，其他阈值是整个输入文件的累计次数。

| JSON 键 | 计量单位 | 判定依据 |
| --- | --- | --- |
| `max_zero_target_ratio` | 0 到 1 的数 | 零有效目标对话数除以全部对话数 |
| `max_supervised_prompt_targets` | 词元 | 可归因于用户或系统正文的有效目标 |
| `max_supervised_tool_response_targets` | 词元 | 工具返回内容中被监督的有效目标，助手发起的调用单独归因 |
| `max_partial_turn_loss` | 轮次 | 同一对话内，部分保留正文的助手轮次仍有目标，另一些没有目标，统计后者 |
| `max_missing_turn_eos` | 轮次 | 原对话至少有两次助手输出，保留正文的轮次缺少可识别且有效的紧邻结束符 |
| `max_masked_assistant_eos` | 词元 | 单轮或多轮中，结束符已经保留且有前驱，但标签被屏蔽 |
| `max_unobserved_assistant_eos` | 轮次 | 模板中无法识别紧邻助手正文的结束符，包括单轮对话 |
| `max_unattributed_mixed_targets` | 词元 | 横跨正文和模板边界，无法完全归因于某一角色的有效目标 |
| `max_truncated_assistant_content_tokens` | 词元 | 被截断的助手正文，无论截断前是否提供其标签 |

以下情况应结合模型模板及任务判断。

- 只训练最后一次回复时，可以省略对部分轮次和所有轮次结束符的限制。被完整截掉的轮次不算作部分轮次失去监督。若希望限制这种丢失，请同时设置 `max_truncated_assistant_content_tokens`。
- 单轮对话的结束符被截断时，状态记录为 `truncated`，不会被当成已保留但被屏蔽的结束符。模型使用其他终止标记时，`unobserved` 表示预检无法识别，需人工核对模板。
- 内联 `<tool_response>` 是格式线索。引用示例也可能命中，用户消息中的内联工具结果可能同时计入提示词与工具结果。各项计数有交集，不能直接相加。详见[多轮和工具调用审计](MULTI_TURN_TOOLCALL_AUDIT.md)。

策略须为非空 UTF-8 JSON 对象。计数阈值必须是非负整数，比例必须是有限数。重复键、未知键、布尔值、字符串和超出范围的值都会报错。与 `--fail-on-zero-targets` 同时使用时，零目标比例上限强制为 0，其余规则保留。

## 长度预览与外部标签

`--lengths` 接受一组正整数，按升序去重。预检对每条对话执行一次完整编码，复用原始位置和掩码计算不同长度下的目标数。左截断时，每档都会排除该档保留序列的第一个位置。**只有配置文件里的 `max_length` 参与策略判定**。预览不会改写配置，也无法证明更长的上下文适合目标模型的显存或位置上限。

使用 `--labels capture.jsonl --policy policy.json` 可以检查真实数据整理器导出的标签。导出记录只描述当前截断区间，无法可靠推断其他长度的标签，所以 `--labels` 和 `--lengths` 互斥。需要比较多个实际长度时，分别导出并审计每档数据。

## 在持续集成中读取结果

| 退出码 | 含义 |
| ---: | --- |
| 0 | 已生成报告，所有启用的规则均通过，或未启用策略 |
| 1 | 已生成报告，至少一条规则超过上限 |
| 2 | 参数、策略或输入校验失败，无法作出判定 |

为每次任务选择独立的输出目录，先检查退出码，再读取本次报告。策略文件无效时，命令不会覆盖已有报告。可用下面的代码从失败示例提取触发规则及涉及的对话。

```python
import json
from pathlib import Path

report = json.loads(Path("out/policy/preflight.json").read_text(encoding="utf-8"))
for check in report["policy"]["checks"]:
    if not check["passed"]:
        print(check["rule"], check["actual"], check["limit"], check["example_ids"])
```

`policy.passed` 汇总本次判定，`policy.sha256` 保存策略文件的 SHA-256。仅启用旧开关时摘要为 `null`。每条超限规则最多列出 5 个示例 ID，完整记录见 `rows`。长度预览保存在 `length_sweep`。只有启用对应选项时才会生成这些字段，原有预检报告仍使用 schema 1。

报告可能包含业务对话片段和样本 ID。对外分享时请使用公开或已脱敏的数据。
