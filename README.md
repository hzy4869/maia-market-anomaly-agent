# MAIA — Market Anomaly Investigation Agent

MAIA 调查美股中「公司公布了正面消息，股价随后下跌」的事件。输入股票代码和目标日期，Agent 会找到最近的合格披露，提出可能的跌因，主动查证，并生成一份可以追溯到原文的调查报告。

**输入**：股票代码与目标日期　｜　**输出**：事件时间线、候选跌因、证据引用和归因结论

[Agent 架构](#agent-架构) · [一次真实调查](#一次真实调查) · [100 起事件实验](#100-起事件实验) · [运行演示](#运行演示) · [代码入口](#代码入口)

## Agent 架构

事件发现先根据 SEC 披露和 Yahoo Finance 日线定位案例。下图展示合格事件进入 LangGraph 后的默认调查路径。各节点共享同一份状态，记录事件、当前假设、证据、已执行查询和剩余补查轮次。

~~~mermaid
flowchart TD
    A["股票代码 + 目标日期"] --> B["事件发现 · SEC 披露 + 日线行情"]
    B -->|找到事件| C
    subgraph LG["LangGraph 调查循环"]
        C["validate_event · 核对行情与初始证据"]
        D["investigate · 提出或修订跌因假设"]
        E["countercheck · 设计反证检验"]
        F["retrieve · 调用工具并更新证据"]
        G["review · 审核引用"]
        H["conclude · 比较候选跌因"]
        C --> D
        D --> E
        E -->|有可执行查询且还有轮次| F
        F -->|需要复评| D
        E -->|结束取证| G
        F -->|结束取证| G
        G --> H
    end
    H --> I["报告与结构化记录"]
~~~

| 模块 | 职责 |
| --- | --- |
| **DeepSeek** | 理解披露和新闻，提出候选跌因，为每条假设写出支持条件与反证条件，并解释证据如何改变判断。 |
| **LangGraph** | 管理调查状态与节点间的转移。新证据需要复评时回到假设节点，取证结束后进入审核和归因。 |
| **工具与校验程序** | 获取行情和公开原文，核对时间、逐字引用、财务指标及报告期，计算收益和可比数值。 |

### Agent 如何决定下一步

假设是「行业普跌」时，Agent 可以比较个股、行业 ETF 和同行。假设是「指引弱于预期」时，它可以查公告前的市场估计，并与公司原文按同一财季和口径对照。补查前，反证节点会提出哪些观察会削弱当前解释。取到材料后，Agent 会更新假设及其支持或反对证据。

图里的「有可执行查询且还有轮次」是补查条件。Agent 需要提出当前工具能够处理的具体请求，程序再检查剩余轮次。默认最多 **2 轮补查，每轮最多 3 项查询**。

| 取证工具 | 查什么 |
| --- | --- |
| `local_search` | 已收集的 SEC 附件和案例材料 |
| `market_commentary` | 同期市场报道和分析师解读 |
| `check_earnings_expectation` | 公告前的营收、EPS 或指引估计，与公司披露对照 |
| `compare_peer_returns` | 同一交易窗口的个股、行业 ETF 和已配置同行 |
| `estimate_abnormal_return` | 按公告前行情拟合基准，计算事件异常收益 |
| `search_earnings_call` | 与假设相关的管理层电话会原话 |

归因时，程序先核对引文与来源，再比较公司事实和独立市场解读是否涉及同一个指标、报告期和跌因机制。报告会分别列出首选解释及其证据强度。

## 一次真实调查

以 **NVIDIA（NVDA）** 为例，输入目标日期 **2025-02-25**。系统找到 **2 月 26 日盘后**发布的财报。公司披露季度营收创纪录，达 **393 亿美元，同比增长 78%**。公告后的首次收盘，NVDA 下跌 **8.48%**。

1. **提出解释。** Agent 同时考虑市场提前消化利好、Blackwell 爬坡压低毛利率，以及半导体板块普跌。
2. **按假设选工具。** 第一轮查了同期报道和财报电话会，核对市场在讨论哪些指标。第二轮转向同行行情，检验下跌是否普遍，并查公告前预期来检验市场消化假设。
3. **用证据区分解释。** 同期行业 ETF SOXX 下跌 **5.82%**，NVDA 多跌 **2.66 个百分点**。这组数据说明板块也在下跌，并量化了 NVDA 跌得更深的幅度。报告把行情对照和公司层面的证据分别呈现。

## 100 起事件实验

这项实验检验**多轮取证和反证审核是否会改变方向判断**。选取 18 家公司的 100 起财报事件，用同一个 `deepseek-flash` 模型分别做财报单次判断和 MAIA 多轮调查。两组只使用反应日收盘前公开的材料，先记录相对行业的做多、做空或观望，再用下一交易日开盘至第五个交易日收盘的行情评分。

| 策略 | 盈利 / 成交 | 成交胜率 | 按全部 100 起平均净收益 |
| --- | ---: | ---: | ---: |
| 仅看财报，一次判断 | 16 / 42 | 38.10% | −0.15% |
| MAIA 严格归因，有经审查的主导跌因才给方向 | 13 / 21 | 61.90% | +0.24% |
| MAIA 条件判断，根据已核验事实给出暂定方向 | 15 / 27 | 55.56% | +0.28% |
| 所有事件都相对做空 | 60 / 100 | 60.00% | +0.57% |

严格归因组与财报单次判断在 **55 起**事件上给出了不同方向或观望决定。两种 MAIA 策略的平均净收益都高于财报单次判断，全部相对做空的简单基准在这批样本上收益最高。对于 100 起历史回放，模拟按等名义金额对冲行业 ETF，往返成本为 20 个基点，观望按零计入平均净收益。

## 运行演示

在项目根目录使用 PowerShell，需 Python 3.10 或更高版本。

~~~powershell
python -m venv .venv
$MaiaPython = '.\.venv\Scripts\python.exe'
& $MaiaPython -m pip install -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

在 `.env` 填写 `DEEPSEEK_API_KEY`。模型默认使用 `deepseek-flash`，可通过 `DEEPSEEK_MODEL` 设置。 [配置模板](.env.example)

~~~powershell
& $MaiaPython -m maia.cli --company NVDA --date 2025-02-25 --live
~~~

浏览器窗口会高亮当前节点，可以点击时间线查看每条假设、查询和工具返回。终端会打印报告目录，默认保存在 `runs/<案例ID_时间>/`。

- **`report.md`** 包含事件、候选跌因、结论及逐步取证记录。
- **`state.json`** 保存完整状态，包括证据、工具响应和节点执行轨迹。

## 代码入口

| 文件 | 职责 |
| --- | --- |
| [cli.py](src/maia/cli.py) · [discovery.py](src/maia/discovery.py) | 调查入口、公司匹配和事件发现 |
| [graph.py](src/maia/graph.py) · [reasoning.py](src/maia/reasoning.py) | LangGraph 节点、状态转移和模型任务 |
| [investigation_tools.py](src/maia/investigation_tools.py) · [earnings.py](src/maia/earnings.py) | 工具执行和财务数据核验 |
| [attribution.py](src/maia/attribution.py) · [report.py](src/maia/report.py) | 归因审查和报告生成 |
| [live.py](src/maia/live.py) | 浏览器实时运行视图 |
| [directional_replay.py](src/maia/directional_replay.py) | 历史事件的多空判断与配对评分 |
