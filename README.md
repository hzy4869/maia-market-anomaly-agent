# MAIA — Market Anomaly Investigation Agent

MAIA 是一个面向美股的事件调查 Agent。输入公司和目标日期，它会自动寻找最近的「公司披露了正面消息，股价随后下跌」事件，比较可能的跌因，并生成带原文引用的报告。

- **根据证据调整调查路线。** DeepSeek 写出支持或削弱假设的可观察条件。LangGraph 管理取证、反证审核和假设修订。程序核验资料的可用时间、引文和财报口径。
- **把异常收益纳入调查。** 用事件前样本选择市场、行业或同行对照，检验下跌幅度在扣除共同波动后是否依然异常。
- **在相同预算下检验工具调度。** 封存工具返回，让不同策略面对同一个案例。期望收益策略使用历史工具成功率规划下一步，评分器逐步重算调度，并检查取证覆盖和结论引用。

[快速开始](#快速开始) · [调查架构](#调查架构) · [量化事件研究](#量化事件研究) · [策略对照实验](#封存证据与对照策略)

## 快速开始

在项目根目录使用 Python 3.10+ 和 Windows PowerShell。创建虚拟环境并安装依赖后，将 DeepSeek 密钥填入 `.env` 的 `DEEPSEEK_API_KEY`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

运行 NVIDIA 调查。唯一业务输入是公司和目标日期。

```powershell
.\.venv\Scripts\python.exe -m maia.cli --company "NVIDIA" --date 2025-02-25
```

终端会打印 `runs/<案例ID_时间>/report.md` 的路径。同目录的 `state.json` 保存调查节点输出、工具参数、证据及模型用量。要查看 Agent 如何按假设选择工具，加上 `--tool-policy dynamic --market-commentary`。

默认调用 DeepSeek 官方 API，模型名由 `DEEPSEEK_MODEL` 配置。通用 OpenAI 兼容模式 `--mode api` 读取 `MAIA_API_KEY`、`MAIA_MODEL` 和可选的 `MAIA_BASE_URL`。逐字稿使用独立的可选 `FMP_API_KEY`。[DeepSeek 密钥管理](https://platform.deepseek.com/api_keys)

50 项自动化测试使用模拟响应，无需 API 密钥。可直接运行测试，也可用 `setup.ps1` 一次完成安装、依赖检查和测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 调查架构

```mermaid
flowchart TD
    A["公司 + 日期"] --> B["discovery<br/>SEC 披露 + Yahoo 历史行情"]
    B --> C["validate_event<br/>校验价格窗口与初始证据"]
    C --> D["investigate<br/>DeepSeek 提出或修订假设"]
    D --> E["countercheck<br/>寻找反证和待查问题"]
    E --> F{"有可执行的请求且仍有预算？"}
    F -->|是| G["retrieve<br/>执行工具并写回证据"]
    G -->|有新证据或可继续补查| D
    F -->|否| H["review<br/>审核证据引用"]
    G -->|结束补查| H
    H --> I["conclude<br/>比较候选解释"]
    I --> J["report.md + state.json"]
```

**事件发现。** 支持 SEC 目录中的美股代码和英文公司名。多个股类共用公司名时，请用股票代码。程序按纽约日期查找目标日前后各 365 天内可获取的 SEC 8-K／6-K 披露，按距离排序，同距优先较早的披露。以备案接收时间为事件锚点，用披露前最后一次收盘和披露后第一次收盘计算收益，考虑周末和提前收市。只有股价下跌时，才让 DeepSeek 核验披露及其 HTML 附件中的正面事实。未找到合格事件时，仍会保存筛选报告。SEC 访问受限时可在 `.env` 配置带项目名和联系邮箱的 `SEC_USER_AGENT`。

**调查与补查。** 每个假设记录支持和削弱它的可观察条件。动态模式由 DeepSeek 提出检验和参数，程序检查工具、预算及重复调用。新增假设必须引用本轮通过时间核验的证据。Graph 在拿到新证据后重新审核假设，也可在空结果消耗预算后尝试其他来源。启用 `--earnings-check` 时，会在第一次调查前插入 `verify_earnings` 节点。

## 运行模式与取证工具

| 选项 | 行为 |
| --- | --- |
| 默认 | 搜索案例材料，默认最多两轮补查，每轮最多三项查询。 |
| `--market-commentary` | 允许检索同期新闻和分析师解读。 |
| `--earnings-check` | 生成初始假设前核验季度总营收和 EPS，可用于单独观察财报核验的影响。 |
| `--tool-policy dynamic` | 每轮最多执行一个工具，由 Agent 按假设和上一轮结果选择。 |
| `--tool-policy fixed` | 每轮最多执行一个工具，依次查同行行情、营收与 EPS、电话会。用 `--max-rounds 3` 执行第三项。 |
| `--tool-policy quant-first` | 同样每轮最多一个工具。首轮计算异常收益，剩余预算交给 Agent 按量化结果与假设选择工具。 |
| `--tool-policy contrastive` | 每轮先提出两条竞争假设的不同可观察结果，再执行检验。可与 `--replay-tools` 一起运行受控对照。 |
| `--tool-policy gap-aware` | 回放实验模式。按剩余预算和可补足的证据缺口选择行动，模型提案用于同分决策。需要 `--replay-tools`。 |
| `--tool-policy calibrated` | 用历史工具返回估计行动结果的概率，按期望证据覆盖选择。需要 `--replay-tools` 和训练得到的 `--reliability-profile`。 |
| `--baseline` | 用全部通过时间过滤的输入证据做一次模型分析，跳过补查、反证审核和比较结论。 |

`--max-rounds` 允许 0–3，默认 2。设为 0 时关闭补查；`--no-countercheck` 跳过反证审核。`--tool-policy` 需要至少一轮补查，与 `--earnings-check` 和 `--baseline` 互斥。

```powershell
.\.venv\Scripts\python.exe -m maia.cli --company NVDA --date 2025-02-25 --tool-policy dynamic --market-commentary --max-rounds 2
```

| 取证工具 | 数据源与验证 |
| --- | --- |
| `local_search` | 按关键词检索案例材料，如 SEC 附件。 |
| `market_commentary` | 使用 DeepSeek Search 找报道，核验发布方网页的发布时间、更新时间与原文，并过滤明显转载。事前查询覆盖公告前 7 天，反应查询覆盖公告至调查截止时间。[Search API](https://api-docs.deepseek.com/guides/search/) |
| `compare_peer_returns` | 使用 Yahoo Finance 日收盘价比较同一窗口内的个股、行业 ETF 和配置好的同行。报告记录缺失行情及原始收益差。 |
| `estimate_abnormal_return` | 动态模式可按需调用。用事件前的历史数据选择异常收益基线，比较原始大盘差值、拟合市场模型、大盘加行业 ETF 模型及大盘加不含目标股的同行组合。报告各模型结果和异常程度的历史对照。 |
| `check_earnings_expectation` | 在公告前 14 天的公开预告和 SEC 附件之间核对财季、单位和口径。支持季度总营收、EPS 和前瞻营收、资本开支、费用、毛利率。实际营收与前瞻营收使用不同参数。对指引保留上下限，明确区分缺失、口径不匹配和有效比较。 |
| `search_earnings_call` | 按公司、财季和主题检索逐字稿。核验逐字稿可用时间，或用 SEC 公告证明发言在公开电话会中可获得。[FMP 逐字稿 API](https://site.financialmodelingprep.com/developer/docs/stable/search-transcripts) |

### 阅读报告

- `Conclusion` 将首选解释与归因状态分开，即使结果为 `inconclusive`，仍可列出当前证据最强的线索。
- `Investigation steps` 按执行顺序用 `[PLAN]`、`[SEARCH]`、`[REASSESS]` 等标签记录为何查、查到什么以及如何影响假设。
- `Candidate explanations` 和 `Evidence ledger` 用证据编号连接检验条件与原始材料。`state.json` 另存工具参数、结构化结果、运行轨迹和模型用量。

每次 API 调用有超时、输出长度与重试上限。实际账单以 DeepSeek 为准。

## 真实案例验证

下面是已跑通的公司和目标日期。将任一行的代码和日期代入快速开始命令即可复现，模型生成的假设编号和措辞可能变化。

| 公司 | 目标日期（纽约时间） |
| --- | --- |
| Meta（META） | 2024-04-23 |
| NVIDIA（NVDA） | 2025-02-25 |
| Tesla（TSLA） | 2025-07-22 |
| Microsoft（MSFT） | 2025-01-28 |
| Alphabet（GOOGL） | 2025-02-03 |
| Amazon（AMZN） | 2025-02-05 |
| Apple（AAPL） | 2024-11-01 |
| Adobe（ADBE） | 2024-12-11 |
| AMD（AMD） | 2024-10-29 |

### 固定取证与动态取证的对照

Meta、NVIDIA 和 Tesla 各使用同一份冻结案件、同一模型和两次工具调用上限，分别运行固定和动态模式。工具一次调用可能发出多个外部请求，因此对照的是工具步骤上限。

| 案例 | 固定取证 | 动态取证 |
| --- | --- | --- |
| Meta | 核实 META 比 XLC 多跌 **7.00 个百分点**。 | 找到指向费用和资本开支的同期报道，并核实相同行情差。单独回放核实了 **350–400 亿美元**的全年资本开支指引，仍缺可匹配的事前预期。 |
| NVIDIA | 较 SOXX 多跌 **2.66 个百分点**，把毛利率承压列为首选。 | 核实相同行情差，并补查关于 Blackwell 和利润率的市场解读，仍需证据区分具体跌因。 |
| Tesla | 核实营收比所引用的公告前预期低 **1.07%**。 | 这次配对运行没有核实营收预期差。另一次端到端运行先查同行，再查分析师解读，确认 TSLA 比 CARZ 多跌 **7.79 个百分点**。 |

六份配对报告的归因状态都是 `inconclusive`。在这个小样本里，动态模式有时拿到更贴近争议的材料，也有时跳过较有用的定量检验。FMP 适配器通过模拟 HTTP 测试，这组实验未使用线上 FMP 密钥。

可以用仓库自带的 NVIDIA 案例跑同样的策略对照。若要复用自己已经发现的案件，从其 `state.json` 导出 `case` 对象，作为两条命令的共同输入。联网检索返回可能随时间变化。

```powershell
.\.venv\Scripts\python.exe -m maia.cli examples/nvda_fy2025_q4.json --tool-policy fixed --market-commentary --max-rounds 2 --output runs/fixed
.\.venv\Scripts\python.exe -m maia.cli examples/nvda_fy2025_q4.json --tool-policy dynamic --market-commentary --max-rounds 2 --output runs/dynamic
```

## 代码入口

| 文件 | 职责 |
| --- | --- |
| `src/maia/models.py` | 案例、价格窗口、证据、假设、查询和结论的结构校验 |
| `src/maia/providers.py` | 证据工具协议与本地关键词检索实现 |
| `src/maia/commentary.py` | 多渠道市场报道搜索、发布方时间核验与转载去重 |
| `src/maia/discovery.py` | 根据公司和日期发现 SEC 披露，用行情及披露原文筛选 |
| `src/maia/market.py` | SEC 财报公告与美国股票、基准日收盘价采集 |
| `src/maia/reasoning.py` | 模型 API 以及调查、反证审核和结论提示词 |
| `src/maia/graph.py` | LangGraph 状态、工具调度、补查循环、新假设准入、引用检查和结论 |
| `src/maia/investigation_tools.py` | 同行行情对照、财报核验和电话会摘录 |
| `src/maia/event_study.py` | 事件研究的样本切分、模型选择、异常收益计算和行情快照回放 |
| `src/maia/replay.py`、`replay_eval.py` | 封存证据、注入来源故障，并按预先标注的证据目标评分 |
| `src/maia/routing.py` | 根据证据能力、真实返回和剩余预算计算下一步，记录候选行动的覆盖收益 |
| `src/maia/routing_calibration.py` | 从训练事件估计工具返回分布，并在不同事件上检查成功概率 |
| `src/maia/earnings.py` | 数字、时间、财季与指标口径校验，预期差和指引区间比较 |
| `src/maia/report.py` | 确定性 Markdown 报告 |
| `src/maia/cli.py` | 命令行配置和运行结果保存 |
| `examples/nvda_fy2025_q4.json` | 已整理的真实 NVIDIA 财报案例 |
| `tests/test_investigation.py` | 时间泄漏、引用伪造、循环边界和事件退出测试 |

## 量化事件研究

工具使用相邻交易日的收盘价，按时间顺序将公告前数据分成 **120 日拟合、30 日选型和 60 日历史对照**。在前 120 个收益上拟合系数，按随后 30 日的绝对误差选基线，候选包括简单大盘差值。最后 60 日只用作历史残差对照。事件收益不进入任何预处理窗口。缺单日收盘价时不会跨日补成一个收益；缺少行业或同行数据时保留可用基线。

Agent 可用 `estimate_abnormal_return` 检验「这次走势在给定市场和行业表现后是否仍异常」。工具保留各规格的结果、样本日期和原始收益差，避免在模型碰巧给出更大跌幅时选择它。比较使用事件当天已实现的因子收益，回答的是事后异常程度；历史尾部频数不是正式显著性检验。行业 ETF 可能持有目标股，因此另提供不含目标股的同行篮子作敏感性对照。[MacKinlay 事件研究方法](https://www.bu.edu/econ/files/2011/01/MacKinlay-1996-Event-Studies-in-Economics-and-Finance.pdf)

| 历史事件 | 个股减大盘 | 事前选定的模型 | 模型估算异常收益 | 60 个历史残差中更低或相等的数量 |
| --- | ---: | --- | ---: | ---: |
| Meta 2024 Q1 | −10.18 个百分点 | 市场 + XLC | −4.67% | 0 |
| NVIDIA FY2025 Q4 | −6.88 个百分点 | 市场 + AMD、AVGO 同行篮子 | −2.67% | 10 |
| Tesla 2025 Q2 | −8.23 个百分点 | 简单大盘差值 | −8.23% | 1 |

三个案例是已知下跌事件，适合检查算法行为。Meta 对基准选择最敏感，用同行篮子时异常收益约为 −9.98%。NVIDIA 的异常跌幅随行业对照明显缩小；Tesla 的历史验证保留了简单基线。这个小样本还不足以评估总体有效性。

用同一个案件分别运行 `--tool-policy dynamic` 和 `--tool-policy quant-first`，可以对照强制首轮量化是否改变了第二轮的取证选择。两组共享 `--max-rounds` 上限。

初次对照使用三个冻结案件和每组两次调用。先量化组的三份结论全部引用量化证据，自由选择组只有 Tesla 主动调用了量化工具。Meta 的第二步从财报预期核验变成了同期解读；NVIDIA 和 Tesla 的第二步仍选择同期解读。六组都保留 `inconclusive`。每种策略仅运行一次，新闻与财报预告检索仍使用实时工具，结果说明两种策略在这些运行中的行为差异。

以下命令可以单独验证量化计算。第一条下载行情并保存快照，第二条从同一价格输入离线回放，两条都无需 DeepSeek 密钥。

```powershell
.\.venv\Scripts\python.exe -m maia.event_study --case examples/nvda_fy2025_q4.json --output runs/event_study/NVDA.json
.\.venv\Scripts\python.exe -m maia.event_study --replay runs/event_study/NVDA.json --output runs/event_study/NVDA-replay.json
```

## 封存证据与对照策略

工具回放将一个案件、有限的行动菜单和每项行动已经通过时间过滤的响应封存在同一份 JSON 中。模型先看到行动 ID 与查询描述，执行后才看到相应证据。程序用封存的参数执行选中的行动，并将证据与结果写入原来的调查轨迹。这使两组在选择同一行动时得到完全相同的材料。

- `dynamic` 由模型自由决定如何在菜单内分配调用预算。
- `contrastive` 要求每次调用先比较两条仍在调查的假设，并写出两种不同的可观察结果。程序检查假设引用与预测是否不同，记录预测、实际结果及模型评估。模型仍需判断预测的内容能否区分两条假设。
- 用 `--mask` 封存一次可复现的来源不可用场景。相应行动仍在菜单中，执行时返回 `unavailable`。也可在两组都传入 `--replay-first-action`，用一次共同的故障调用作为开局，再比较下一步行动。

从既有运行记录构建行动菜单。每项用 `ACTION=STATE#CALL` 指定，所引用记录必须来自同一个冻结案件。应选用描述待查问题的查询，以免在菜单中提前透露工具结果。下例的 `fixed` 与 `quant-first` 记录路径需替换成实际生成的 `state.json`。

```powershell
.\.venv\Scripts\python.exe -m maia.replay --entry "event=runs/quant-first/state.json#R1-Q1" --entry "peers=runs/fixed/state.json#R1-Q1" --entry "earnings=runs/fixed/state.json#R2-Q1" --output runs/tapes/NVDA.json
.\.venv\Scripts\python.exe -m maia.cli --replay-tools runs/tapes/NVDA.json --tool-policy dynamic --max-rounds 2 --output runs/replay-trials/NVDA/dynamic
.\.venv\Scripts\python.exe -m maia.cli --replay-tools runs/tapes/NVDA.json --tool-policy contrastive --max-rounds 2 --output runs/replay-trials/NVDA/contrastive
```

回放仍调用模型。工具响应来自本地封存文件。若要评分，在 `runs/tapes/manifest.json` 为各场景声明 `tape` 相对路径和 `targets`，每项目标包含 `question` 与 `evidence_ids`。在查看策略结果前确认哪些证据回答哪个问题，避免用模型是否给出了确定结论评分。评分器核对回放摘要、工具响应和预算，报告目标证据覆盖、结论引用、首条证据的调用次数、故障后恢复及模型 token 用量。

```powershell
.\.venv\Scripts\python.exe -m maia.replay_eval --manifest runs/tapes/manifest.json --runs runs/replay-trials --output runs/replay-score.json
```

首轮在 Meta、NVIDIA、Tesla 和 Tesla 财报预期源故障四个场景各运行两次两种策略，每次限两项工具行动。两种策略各找到 **4/12** 个预先标注的证据目标，找到的四项均进入结论引用。对照策略平均使用约 44.5k 模型 token，自由策略约 52.5k。这是小样本中的观测值。

故障复验把同一次财报预期源故障设为首轮行动，两种策略各再执行两次。四次都改查同期报道，并保留不确定归因，但都没有转向能够回答剩余量化目标的异常收益工具。显式的假设对照提高了决策可审计性。这个试验没有显示证据覆盖或故障恢复的提升。

### 按证据缺口分配预算

`gap-aware` 把行动映射到可补足的证据问题。异常收益和经过核验的财报预期差可提供较强的定量证据。原始同行收益差、缺少市场预期的财报数据以及同期报道提供不同类型的背景信息。每个问题按已获得的最高证据等级计入覆盖；一次失败调用消耗预算，保持该问题待查。

每轮枚举剩余预算内的行动组合，最大化乐观覆盖上界，再按本步覆盖增益和模型提案打破平局。执行后根据真正取得的证据重新计算。这个策略是透明的评分规则，能力上界是工程设定。运行时只读取候选行动的参数和已经返回的证据。评分时才使用封存答案计算可达上限，并从已观察状态重算调度决策。

```powershell
.\.venv\Scripts\python.exe -m maia.cli --replay-tools runs/tapes/NVDA.json --tool-policy gap-aware --max-rounds 2 --output runs/replay-trials/NVDA/gap-aware
```

采用每次两项调用、每种策略重复两次的设置，补跑了 26 次模型实验。开发集复用了之前冻结的对照记录。保留集的 AMZN、GOOGL 和 MSFT 在调度规则确定后使用，证据目标在策略运行前已标注。

| 场景 | 自由策略 | 显式对照策略 | 按缺口调度 |
| --- | ---: | ---: | ---: |
| 开发集，命中证据目标 | 4/12 | 4/12 | **10/12** |
| 三个保留案例，命中证据目标 | 4/10 | — | **6/10** |
| Tesla 财报源首轮失效，用剩余一次调用取得备用证据 | 0/2 | 0/2 | **2/2** |
| Tesla 行情源首轮失效，用剩余一次调用取得备用证据 | 0/2 | — | **2/2** |

保留集的六项调度器命中全部是异常收益证据；自由策略的四项命中全部是同期解读。三个保留案例的封存财报比较都无法核验预期差，而调度器仍将一次调用分配给该工具。保留集平均模型用量从约 45.5k 增至 50.9k token。两次故障都来自同一个 Tesla 案件，两组共享开局和预算。结果说明调度器如何取舍证据类型与故障后的剩余调用；跌因正确率需要单独评估。

### 按历史成功率计算期望取证收益

`calibrated` 根据训练带上同类工具的返回，区分完整、部分和空结果，并对空结果与完整结果各加入一个伪计数。定量预期差只有核验成功才计入这一缺口的收益。只拿到实际值的记录仍会保留供分析。同期报道的成功表示取得可用背景材料。

规划器针对每个候选行动，枚举可能的工具结果，并按其概率计算后续最优行动的期望收益。同一个问题按最高证据等级计分，避免重复累加。程序拒绝用训练事件测试校准策略，评分器验证整批运行使用同一份可靠性档案，并逐步重算调度。模型提案用于同分决策。

```powershell
.\.venv\Scripts\python.exe -m maia.routing_calibration --tape runs/tapes/train-a.json --tape runs/tapes/train-b.json --output runs/calibration/prior.json
.\.venv\Scripts\python.exe -m maia.routing_calibration --evaluate-profile runs/calibration/prior.json --tape runs/tapes/holdout.json --output runs/calibration/diagnostic.json
.\.venv\Scripts\python.exe -m maia.cli --replay-tools runs/tapes/holdout.json --tool-policy calibrated --reliability-profile runs/calibration/prior.json --max-rounds 2 --output runs/replay-trials/holdout/calibrated
```

**三案例保留集。** 用 META、NVDA、TSLA、AMZN、GOOGL、MSFT 的历史工具返回拟合成功率。用 AAPL、ADBE、AMD 的独立事件回放评估，两种策略每个事件各运行两次，每次限两项工具行动。证据目标在运行前标注，原始回放文件和评分 JSON 保存在本地 `runs/`，命令中的文件名需替换为自己的回放记录。

| 回放指标 | `gap-aware` | `calibrated` |
| --- | ---: | ---: |
| 找到预先标注的证据目标 | 8/12 | **10/12** |
| 结论引用相应证据 | 8/12 | **10/12** |
| 首次调用即命中至少一个目标 | 2/6 | **6/6** |
| 未能核验预期差的财报调用 | 4 | **0** |
| 每次运行平均模型 token | 54.2k | 53.4k |

两次调用最多能覆盖 10 项，因为 AMD 每次有三个目标，分别需要三项行动。校准策略选了异常收益和同期解读，补上了 Adobe 的指引解读。它也在两次 AMD 运行中跳过了可核验的营收预期差。按缺口策略查到 AMD 实际营收比所引用的事前预期高约 **1.34%**，与同期报道指出的前瞻指引担忧是两个独立的事实。两组共 12 份报告均保留 `inconclusive`。

概率诊断对全部 12 项封存响应计分，包括策略未选择的行动。六个训练事件中，营收或 EPS 预期差只有一次取得完整比较；平滑后预测概率为 25%，保留集实际为 1/3，Brier 分数为 0.229（固定预测 50% 时为 0.250）。这次比较同时改变了成功率建模和部分财报证据的计分，衡量的是整套策略的效果。保留事件与训练事件不重合，部分保留事件发生在训练事件之前。这是小样本回顾性评估，指标衡量预先标注的证据覆盖。共享数据源发生相关故障时，仍需单独检验规划器对结果分布的近似。

## 复现旧案例与指定事件

可以直接传入预备案例 JSON。复制 `examples/nvda_fy2025_q4.json`，替换股票、公告、同一交易窗口的股票与基准价格，以及带时区和来源的证据。正面消息由用户填写，引用需在截止时间内，模型会区分同比增长与超市场预期。

也可以从指定的美国上市公司财报公告自动建立案例。按 `examples/nvda_fy2025_q4_event.json` 填写 SEC CIK、accession 和财报附件名、前后两个交易日的纽约时间 16:00 以及调查截止时间。在 `.env` 添加 `SEC_USER_AGENT=MAIA 你的联系邮箱`，然后运行：

```powershell
.\.venv\Scripts\python.exe -m maia.cli --event examples/nvda_fy2025_q4_event.json
```

程序用 SEC 备案接收时间定位事件，从财报附件提取证据，并从 Yahoo Finance 下载相同两个交易日的股票和基准收盘价。两者均按 Close 列计算价格涨跌，不含现金分红收益。提前收市日也以纽约 16:00 作为保守的日数据可用时间。外部源拒绝访问或缺少交易日数据时会报错，可以改用预备案例。补充新闻可填在输入的 `evidence` 中，系统会在提供给模型前过滤晚于截止时间的材料。

## 当前限制与下一步

- 事前预期依赖公开预告和可核验的发布时间。当前没有接入独立的历史一致预期数据库。
- 同行对照使用预设股票组，覆盖 META、NVDA、TSLA、MSFT、GOOGL 和 AMZN。日收盘收益差提供相对表现对照，无法单独确认下跌原因。
- 媒体和电话会覆盖受源站、历史数据权限及时间元数据影响。程序核验来源、引用和确定性计算，模型对证据含义的解释仍需复核。
- 策略对照采用挑选的历史下跌事件。扩展实验可按事件日期划分训练与保留集，并单独评估来源故障相关性和归因质量。

[LangGraph 架构文档](https://docs.langchain.com/oss/python/langgraph/overview) · [TradingAgents 业务角色参考](https://github.com/TauricResearch/TradingAgents)
