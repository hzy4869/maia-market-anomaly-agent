# MAIA — Market Anomaly Investigation Agent

MAIA 是 FTEC5660 的美股事件调查项目。输入公司和目标日期，程序会自动寻找最近的「披露含正面消息，但股价下跌」事件。DeepSeek 提出可检验的跌因假设，LangGraph 根据每轮返回的证据推进调查。报告给出首选解释、归因状态、证据与反证，以及下一项最值得核实的信息。

已有 DeepSeek 密钥时，在项目根目录只输入公司和目标日期：

```powershell
.\.venv\Scripts\python.exe -m maia.cli --company "NVIDIA" --date 2025-02-25
```

要演示 Agent 如何按假设选择工具，加上 `--tool-policy dynamic --market-commentary`。

支持 SEC 目录中的美股代码和英文公司名。公司名对应多个股类时，请用股票代码。日期按纽约时间解释。

程序自动查找目标日期前后各 365 天内的 SEC 8-K／6-K 披露，并下载股票与基准的日收盘价。按披露日期与目标日期的日历天数差排序，同距离优先较早的披露。对每个候选，用披露前最后一次收盘和披露后第一次收盘计算收益，自动处理盘后披露、周末和提前收市。只有股价下跌时，才下载 SEC 披露及其 HTML 附件，由 DeepSeek 判断是否包含实质正面事实，并核对支持该判断的原文。找到第一条符合条件的事件后，开始完整调查。

输出目录包含面向读者的 `report.md` 和用于复查的 `state.json`。运行完成后，终端会打印报告路径。未找到符合条件的事件时，仍会生成筛选报告，标明行情或披露缺失的候选。

这个入口覆盖可获取的 SEC 8-K／6-K 及 HTML 附件。它使用备案接收时间作为事件时间，媒体或公司网站可能更早发布。自动模式默认识别为本项目。SEC 拒绝访问时，可以在 `.env` 中配置 `SEC_USER_AGENT` 项目名和联系邮箱。搜索最远到运行当天，只分析已完成的价格窗口。

## 快速开始（Windows PowerShell）

可在项目根目录运行一键安装与验证脚本，无需激活虚拟环境：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

脚本会创建或复用 `.venv`，安装项目依赖，检查依赖冲突，运行全部测试并记录 `requirements.lock.txt`。测试使用模拟响应，不需要模型密钥。安装依赖时需要访问 Python 包索引。

在项目根目录运行，使用 Python 3.10 或以上：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

输出位于 `runs/<案例ID_时间>/report.md` 和 `state.json`，后者保存实际使用的证据、各节点输出、运行配置和审核问题。

## 使用 DeepSeek 官方 API

在 [DeepSeek 开放平台](https://platform.deepseek.com/api_keys) 创建 API Key。若项目根目录还没有 `.env`，先执行以下命令，再用编辑器将密钥填入 `DEEPSEEK_API_KEY=` 后面。也可以直接设置同名环境变量。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

保存 `.env` 后，可用已整理的 NVIDIA 案例验证分析、反证审核和结论调用：

```powershell
.\.venv\Scripts\python.exe -m maia.cli examples/nvda_fy2025_q4.json --max-rounds 0
```

默认模式为 `deepseek`，直接调用 `https://api.deepseek.com/chat/completions`。默认模型为 `deepseek-flash`，可通过 `DEEPSEEK_MODEL=deepseek-v4-pro` 切换。上面的命令会发送已检索且在时间窗口内的证据并按 DeepSeek 的规则计费。

通用接口模式 `--mode api` 读取 `MAIA_API_KEY`、`MAIA_MODEL` 和可选的 `MAIA_BASE_URL`。

`DEEPSEEK_API_KEY` 同时用于财报预告和市场解读搜索。电话会逐字稿使用独立的 `FMP_API_KEY`，也可以从案例中读取带可核验时间的逐字稿。只有用到电话会工具时才需要配置该数据源。

## 调查流程

```mermaid
flowchart TD
    A["公司 + 日期"] --> B["SEC 披露 + Yahoo 历史行情<br/>选择最近的合格事件"]
    B --> C["LangGraph 核验事件和初始证据"]
    C --> D["DeepSeek 提出或修订假设<br/>定义支持与削弱条件"]
    D --> E["反证审核"]
    E --> F{"有可执行的请求且仍有预算？"}
    F -->|是| G["程序执行工具<br/>核验时间、数值和引用"]
    G -->|获得新证据或还有补查预算| D
    F -->|否| H["审核引用并比较候选解释"]
    G -->|无新证据且预算用完| H
    H --> I["report.md + state.json"]
```

每个初始或新增假设都记录支持和削弱它的可观察条件。动态模式由 DeepSeek 提出下一项检验和参数，程序负责检查可用工具、预算及重复调用，并将结果写回调查状态。新增假设必须引用本轮通过时间核验的新证据。

## 运行模式与取证工具

| 选项 | 行为 |
| --- | --- |
| 默认 | 搜索案例材料，默认最多两轮补查，每轮最多三项查询。 |
| `--market-commentary` | 允许检索同期新闻和分析师解读。 |
| `--earnings-check` | 生成初始假设前核验季度总营收和 EPS，可用于单独观察财报核验的影响。 |
| `--tool-policy dynamic` | 每轮最多执行一个工具，由 Agent 按假设和上一轮结果选择。 |
| `--tool-policy fixed` | 每轮最多执行一个工具，依次查同行行情、营收与 EPS、电话会。用 `--max-rounds 3` 执行第三项。 |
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
| `check_earnings_expectation` | 在公告前 14 天的公开预告和 SEC 附件之间核对财季、单位和口径。支持季度总营收、EPS 和前瞻资本开支、费用、毛利率。对指引保留上下限，明确区分缺失、口径不匹配和有效比较。 |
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

### 固定取证与动态取证的对照

Meta、NVIDIA 和 Tesla 各使用同一份冻结案件、同一模型和两次工具调用上限，分别运行固定和动态模式。工具一次调用可能发出多个外部请求，因此对照的是工具步骤上限。

| 案例 | 固定取证 | 动态取证 |
| --- | --- | --- |
| Meta | 核实 META 比 XLC 多跌 **7.00 个百分点**。 | 找到指向费用和资本开支的同期报道，并核实相同行情差。单独回放核实了 **350–400 亿美元**的全年资本开支指引，仍缺可匹配的事前预期。 |
| NVIDIA | 较 SOXX 多跌 **2.66 个百分点**，把毛利率承压列为首选。 | 核实相同行情差，并补查关于 Blackwell 和利润率的市场解读，仍需证据区分具体跌因。 |
| Tesla | 核实营收比所引用的公告前预期低 **1.07%**。 | 这次配对运行没有核实营收预期差。另一次端到端运行先查同行，再查分析师解读，确认 TSLA 比 CARZ 多跌 **7.79 个百分点**。 |

六份配对报告的归因状态都是 `inconclusive`。新增工具让同行走势和个别预期差可以直接复核。在这个小样本里，动态模式有时拿到更贴近争议的材料，也有时跳过较有用的定量检验。31 项自动测试通过，覆盖工具选择、数据缺失、指引区间比较、逐字稿时间过滤与模型输出格式重试。FMP 适配器通过模拟 HTTP 测试，尚未在这些实验中使用线上密钥验证。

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
| `src/maia/earnings.py` | 数字、时间、财季与指标口径校验，预期差和指引区间比较 |
| `src/maia/report.py` | 确定性 Markdown 报告 |
| `src/maia/cli.py` | 命令行配置和运行结果保存 |
| `examples/nvda_fy2025_q4.json` | 已整理的真实 NVIDIA 财报案例 |
| `tests/test_investigation.py` | 时间泄漏、引用伪造、循环边界和事件退出测试 |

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
- 后续评测可冻结工具响应并扩大覆盖案例，比较策略找到首条区分性证据所需的调用和时间。

[LangGraph 架构文档](https://docs.langchain.com/oss/python/langgraph/overview) · [TradingAgents 业务角色参考](https://github.com/TauricResearch/TradingAgents)
