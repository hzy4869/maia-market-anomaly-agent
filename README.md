# MAIA — Market Anomaly Investigation Agent

MAIA 调查美股中「公司披露了正面消息，股价随后下跌」的事件。输入股票代码和目标日期，它会寻找最近的合格披露，比较可能的跌因，并生成带原文引用的报告。

项目的重点是**让调查过程可审查**。每条假设都对应可观察的检验条件，取证结果可以触发补查、修订假设或结束调查。封存回放可以让不同策略在同一批材料和工具预算下接受比较。

[快速开始](#快速开始) · [调查流程](#调查流程) · [如何阅读报告](#如何阅读报告) · [实验结果](#实验结果) · [复现实验](#复现实验) · [代码与测试](#代码与测试)

## 快速开始

需要 Python 3.10 或更高版本。以下命令在项目根目录的 PowerShell 中运行。

~~~powershell
python -m venv .venv
$MaiaPython = '.\.venv\Scripts\python.exe'
& $MaiaPython -m pip install -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

编辑 `.env`，填写 `DEEPSEEK_API_KEY`。默认模型为 `deepseek-flash`，可通过 `DEEPSEEK_MODEL` 修改。SEC 拒绝访问时，可将 `SEC_USER_AGENT` 设为项目名称和联系邮箱。电话会逐字稿支持可选的 `FMP_API_KEY`，也会尝试检索公开来源。 [配置模板](.env.example)

~~~powershell
& $MaiaPython -m maia.cli --company NVDA --date 2025-02-25 --live
~~~

这个命令让 MAIA 以纽约日期 2025-02-25 为起点寻找 NVIDIA 的事件。终端打印报告路径，默认写入 `runs/<案例ID_时间>/`。带 `--live` 时，浏览器会展示实时节点、调用次序、证据编号和耗时。浏览器打开失败时可复制终端地址。查看完后点击「关闭查看器」或在终端按 `Ctrl+C`。

| 常用选项 | 用途 |
| --- | --- |
| `--company` / `--date` | 输入 SEC 目录中的美股代码或英文公司名，以及纽约目标日期。公司有多个股票代码时，建议直接用代码。 |
| `--max-rounds` | 控制补查轮次，默认 2，取值 0–3。 |
| `--no-market-commentary` | 关闭同期市场报道检索。公司与日期入口默认启用该检索。 |
| `--earnings-check` | 在形成初始假设前尝试核验季度总营收和 EPS。 |
| `--tool-policy dynamic` | 每轮限一次工具调用，观察 Agent 如何取舍。该选项需至少一轮补查，且与 `--earnings-check` 互斥。 |
| `--output` | 指定报告目录。默认是 `runs/`。 |

查阅全部选项可运行 `python -m maia.cli --help`。网络调查和模型回放会消耗 DeepSeek API 额度。

## 调查流程

~~~mermaid
flowchart TD
    A["股票代码 + 目标日期"] --> B["发现最近的合格披露"]
    B -->|找到事件| C["校验行情和初始证据"]
    B -->|无合格事件| J["保存报告"]
    C --> D["形成或修订跌因假设"]
    D --> E["提出反证检验"]
    E -->|有待查证据且有预算| F["调用工具并核验证据"]
    F -->|需要复评| D
    E -->|取证结束| G["审核引用与证据缺口"]
    F -->|取证结束| G
    G --> H["比较候选跌因"]
    H --> J
~~~

- **发现事件。** 在目标日期前后各 365 天内查找 SEC 8-K 或 6-K，按距离检查。以披露前最后一次收盘和披露后第一次收盘为价格窗口。模型从跌幅符合条件的公告中定位有利事实，程序核对逐字引用。
- **检验不同解释。** LangGraph 管理假设、工具结果和剩余预算。模型说明哪些观察支持或削弱各个假设，程序检查证据时间、引用和重复调用。补查有新发现时，调查可以回到假设节点。
- **审查归因。** 将公司原文与同期独立市场解读配对，检查指标、报告期和反证。满足归因条件时给出 `leading`。证据仍不足时保留 `inconclusive` 及当前首选线索。

| 取证工具 | 用途 |
| --- | --- |
| `local_search` | 检索已收集的 SEC 文件和案例材料。 |
| `market_commentary` | 按发布渠道寻找同期报道，核验发布时间、修订时间及原文。 |
| `check_earnings_expectation` | 比较公告前估计与 SEC 披露中的营收、EPS 或指引，检查财季、单位和口径。 |
| `estimate_abnormal_return` | 用公告前行情选择基准并计算异常收益。 |
| `compare_peer_returns` | 对照同一交易窗口内的个股、行业 ETF 和配置好的同行。 |
| `search_earnings_call` | 按公司、财季和主题检索管理层发言。 |

## 如何阅读报告

先看 `Conclusion`，确认首选解释和归因状态。再看 `Attribution checks`，核对公司和媒体的原文是否支持同一个机制。最后从 `Investigation steps` 和 `Evidence ledger` 追溯查询、反证和引用。

| 文件 | 内容 |
| --- | --- |
| `report.md` | 面向读者的调查报告，包括事件时间、收益、候选跌因和证据缺口。 |
| `state.json` | 机器可读的证据、模型用量、工具响应、节点轨迹和记录时间。可作为调试或回放输入。 |

## 实验结果

### 100 起财报事件的配对回放

从固定的 18 家公司中按公告时间选取最近的 100 起合格事件，覆盖 2022-09-15 至 2026-10-28，包含试跑的 19 起及 81 起新增事件。其中 95 起有符合截止时间的外部材料，严格归因流程在 25 起中找到主导跌因。

同一个 `deepseek-flash` 模型在相同事件上分别运行财报单次判断和 MAIA 多轮调查。严格版在跌因证据不足时观望，条件版允许根据已核验的事实给出暂定方向。所有信号先根据反应日收盘前的材料生成并保存，评分时才读取入场后的行情。模拟在下一交易日开盘入场，第五个交易日收盘退出，按等名义金额对冲行业 ETF。

| 策略 | 盈利 / 成交 | 成交胜率 | 按全部 100 起平均净收益 |
| --- | ---: | ---: | ---: |
| 仅看财报，一次判断 | 16 / 42 | 38.10% | −0.15% |
| MAIA 严格归因 | 13 / 21 | 61.90% | +0.24% |
| MAIA 条件判断 | 15 / 27 | 55.56% | +0.28% |
| 所有事件都相对做空 | 60 / 100 | 60.00% | +0.57% |

往返成本设为 20 个基点。成交胜率以实际触发的模拟交易为分母，平均净收益将观望按零计入。两种 MAIA 策略都高于财报单次判断，简单的相对做空基准仍有最高的平均净收益。只看新增的 81 起，四组的收益排序相同，分别为 **+0.05%、+0.18%、+0.22%、+0.37%**。

这是用现时模型和历史材料重建的研究试验。档案覆盖不均衡，模型可能记得部分历史事件，成本使用固定假设。前向模拟入口已经实现，仍需积累入场前真实保存的信号来验证表现。

### 故障恢复对照

NVIDIA 营收指引核验失败后，两组从同一检查点出发，使用同一模型，各有一次补查机会。模型组 3 次均选择查预期归档，未找到可用来源。规则引导组 3 次均核实了 FY2026 Q1 营收指引 **430 亿美元 ±2%**。三次都是同一事件的重复试验，均缺公告前市场估计，完整预期差比较仍未完成。

## 复现实验

### 固定工具响应与故障恢复

`maia.replay` 从同一案件的历史工具记录封存动作菜单。封存响应只在选中动作后交给模型。`maia.replay_eval` 按事先标注的证据目标评分，可比较工具策略的覆盖率、调用成本和故障恢复。对已经发生的前瞻指引缺数，可单独从失败调用处分叉。

~~~powershell
$State = 'runs/<已有实验目录>/state.json'
& $MaiaPython -m maia.recovery freeze --state $State --request R2-Q3 --output runs/recovery/checkpoint.json
& $MaiaPython -m maia.recovery compare --checkpoint runs/recovery/checkpoint.json --target-period 'Q1 2026' --output runs/recovery/comparison.json
~~~

上例使用 NVIDIA 的调用编号和预定评分财季。复现其他案件时需替换这两项，可加 `--live` 查看分支。

### 100 起历史回放

`collect` 以股票池和日期范围从 SEC 财报中筛选 5% 及以上的下跌事件。`prepare` 按公告时间固定样本，补录同期报道并封存证据。`run` 和 `context` 生成并保存判断，`score` 才读取后续收益。重跑 `run` 或 `context` 时，程序会复用同一证据包和模型下已保存的逐事件结果。

~~~powershell
$Run = 'runs/directional-100'
$Collection = "$Run/collection.json"
& $MaiaPython -m maia.quant_study collect --spec examples/quant_research_100.json --output $Collection
& $MaiaPython -m maia.directional_replay prepare --collection $Collection --archive-runs runs --limit 100 --collect-commentary --output "$Run/tape.json"
& $MaiaPython -m maia.directional_replay run --tape "$Run/tape.json" --receipts "$Run/signals"
& $MaiaPython -m maia.directional_replay context --tape "$Run/tape.json" --receipts "$Run/signals" --output "$Run/conditional-signals"
& $MaiaPython -m maia.directional_replay score --tape "$Run/tape.json" --receipts "$Run/conditional-signals" --collection $Collection --output "$Run/results.json" --report "$Run/report.md"
~~~

`maia.quant_study backtest` 另提供价格、财务预期差、再加 Agent 证据的三组时间留出测评。默认仅接收在信号时点前已生成的档案。`maia.trade_signal issue-pair` 用于**新事件的前向模拟**，同一模型分别做财报单次判断和完整 MAIA 判断，两组都必须在下一交易日开盘前保存。到期后用 `score-pairs` 评分。两种入口均为研究模拟。

## 代码与测试

| 入口 | 职责 |
| --- | --- |
| [cli.py](src/maia/cli.py) / [discovery.py](src/maia/discovery.py) | 调查命令、公司匹配和事件筛选 |
| [graph.py](src/maia/graph.py) / [investigation_tools.py](src/maia/investigation_tools.py) | LangGraph 调查循环、工具执行和预算 |
| [earnings.py](src/maia/earnings.py) / [attribution.py](src/maia/attribution.py) | 财务数值核验与归因审查 |
| [live.py](src/maia/live.py) / [report.py](src/maia/report.py) | 实时调试、轨迹和报告 |
| [replay.py](src/maia/replay.py) / [recovery.py](src/maia/recovery.py) | 封存工具响应和复现取证失败 |
| [quant_study.py](src/maia/quant_study.py) / [directional_replay.py](src/maia/directional_replay.py) | 财报事件数据集、历史回放与评分 |
| [trade_signal.py](src/maia/trade_signal.py) | 前向模拟信号及时间校验 |

~~~powershell
& $MaiaPython -m pip check
& $MaiaPython -m unittest discover -s tests -q
~~~

测试使用固定样本和模拟响应，无需 API 密钥。公开仓库包含代码、配置模板、测试及可复现的运行说明。本地密钥和原始运行记录由 Git 忽略。
