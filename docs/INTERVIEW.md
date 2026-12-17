# 项目面试说明

本文档用于课程答辩、实验报告和求职面试讲解。重点不是背概念，而是能沿着一次真实
调用链，把“为什么这样设计、失败时怎么办、如何验证”讲清楚。

## 1. 一句话介绍

这是一个自研的最小 DSH-style Agent Harness：用统一的模型适配器连接 DeepSeek，
用插件式工具注册中心和 preset 暴露网页搜索与页面读取能力，用 ReAct 风格主循环完成
“思考-调用工具-回填结果-继续思考”，
再用 Session、JSONL tracing 和 MySQL/SQLite 持久化保证过程可追踪、结果可落地。

## 2. 架构分层

```text
入口层      entry/tui.py、entry/cli.py、entry/api.py
装配层      bootstrap.py
内核层      core/agent.py、core/registry.py、core/adapter.py、core/session.py
能力层      adapters/、tools/
基础设施    storage/、utils/、core/tracing.py
```

各层职责：

- 入口层只负责参数解析、请求校验和结果序列化。
- 装配层把配置转换成对象，是唯一知道“具体实现类”的地方。
- 内核层只依赖抽象，不知道 DeepSeek 的 URL，也不知道网页怎么抓。
- 能力层实现模型协议和工具行为。
- 基础设施层提供重试、URL 安全、HTML 清洗、日志和存储。

这样拆分的好处是：换模型、换数据库、加工具都不需要改 Agent 主循环。

## 3. 核心调用链

1. `Agent.run(task)` 创建单次任务会话；交互式终端用 `Agent.run_turn(session, text)` 复用会话。
2. 首轮写入 `system` 消息；每轮追加一条 `user` 消息，历史上下文继续保留。
3. 每轮从 `ToolRegistry.list_specs()` 获取工具描述和 JSON Schema。
4. 调用 `ModelAdapter.complete(ModelRequest)`。
5. 如果响应包含 `tool_calls`：
   - 把 assistant 的工具调用消息加入上下文。
   - 用 Pydantic 校验工具参数。
   - 并发执行同一批互相独立的工具调用，再按请求顺序把结果包装成 `role=tool` 消息。
   - 记录工具轨迹和 tracing。
   - 进入下一轮。
6. 如果没有工具调用且答案非空，返回最终答案。
7. 超过最大轮数抛 `AgentMaxStepsError`，整体超时抛 `AgentTimeoutError`。

## 4. 高频面试题与答案

### Q1：为什么需要模型适配器抽象？

因为 Agent 不应该和某个厂商的 HTTP 协议绑定。`ModelAdapter` 只定义
`complete()` 和 `stream()` 两个能力，DeepSeek、OpenAI 兼容服务、Mock 都实现同一接口。
这样测试可以注入脚本化模型，生产可以切换供应商，Agent 主循环不需要改。

### Q2：为什么工具注册中心要用装饰器加自动发现？

装饰器让“定义工具”和“注册工具”在同一个位置完成，减少漏注册。自动发现通过
`pkgutil.iter_modules()` 遍历工具包，再用 `importlib.import_module()` 触发模块级装饰器。
发现之后，`ToolPreset` 再按工具名收窄注册表；只有 preset 中的工具会进入模型的
JSON Schema，也只有这些工具可以被 Agent 执行。新增工具需要放到 `harness_agent/tools/`
并加装饰器，再把名字加入需要启用它的 preset；不需要修改 Agent 主循环。

### Q3：preset 在运行时具体做什么？

`TOOL_PRESET` 从 `core/presets.py` 选择一份静态 allowlist。`bootstrap` 先解析 preset，
再自动发现插件并调用 `ToolRegistry.activate_preset()`。激活时会先检查所有名称都已注册，
缺失项会让启动失败；验证通过后注册表只保留白名单工具。这样模型看不到未启用工具，
即使模型猜出名称，执行阶段也会得到“工具不存在”的明确错误。

### Q4：websearch、web_fetch 和 crawl_webpage 有什么区别？

`websearch` 可并发调用 Bing、Firecrawl 和 Tavily，也可为宽泛问题并发执行最多 3 组互补查询；
将来源排名用 RRF 融合、按 URL 去重，并在结果中标注来源。单一请求失败时保留可用结果，
全部搜索后端失败时报告明确错误。
Agent 每轮会把运行环境的当前日期时间加入系统上下文，搜索工具支持近一天、一周、
一个月和一年的时间过滤，避免把相对日期按静态年份解释。
`web_fetch` 只读取指定页面，复用 crawler 的逐跳重定向、大小限制和 SSRF 防护，但不写入数据库；
`crawl_webpage` 是持久化导向的抓取工具。模型可在同一响应中请求搜索与抓取已知 URL，Agent 会并发执行；
搜索返回 URL 之后，Agent 指引模型在下一轮用 `web_fetch` 读取最相关的一条结果，避免猜测地址或过量抓取。
配置多个后端时使用 `WEBSEARCH_BACKENDS=bing,firecrawl,tavily`，并通过环境变量
`TAVILY_API_KEY` 提供 Tavily 凭据。

### Q5：工具 JSON Schema 是怎么来的？

每个工具函数第一个参数必须标注为 Pydantic `BaseModel` 子类。注册中心用
`model_json_schema()` 自动生成字段类型、描述、默认值和 required 列表，再转换成
OpenAI function calling 的 `tools` 结构。这样模型看到的 schema 和运行时校验使用
同一份定义，避免文档与实现漂移。

### Q6：Agent 如何避免死循环？

有三层保护：

1. `AGENT_MAX_STEPS` 限制模型决策轮数，默认 5。
2. 单工具通过 `asyncio.wait_for()` 设置执行超时。
3. 整个任务通过外层 `asyncio.wait_for()` 设置硬超时，默认 90 秒。

达到最大轮数时不会静默截断，而是返回结构化失败结果，便于监控。

### Q7：工具失败为什么要回填给模型，而不是直接终止？

因为很多失败是可恢复的，例如 URL 404、参数写错、临时反爬。把
`TOOL_ERROR[CODE]: message` 作为 tool 消息回填，模型可以换 URL、修正参数或向用户解释。
只有配置错误、任务超时和取消才直接结束。这个策略提高了任务成功率，也让错误对模型可见。

### Q8：流式和非流式怎么统一？

非流式由 `complete()` 返回完整 `ModelResponse`。流式由 `stream()` 逐条产出
`StreamEvent`，事件类型包括 `text_delta`、`tool_call_delta`、`done`。工具调用的参数
JSON 在流中会被拆成多个片段，`aggregate_stream()` 按 `index` 聚合 ID、名称和参数字符串，
最后复用 `ToolCall.from_openai_dict()` 解析。

Agent 主循环接受可选的 `on_text` 回调。TUI 传入回调时走 `stream()`，把文本增量直接
打印到终端，同时按 `index` 聚合工具调用后继续执行；CLI 和 FastAPI 不传回调，仍走
`complete()`。

### Q9：SSE 解析有哪些坑？

- TCP chunk 可能切断 UTF-8 多字节字符，所以使用增量解码器。
- 一个网络 chunk 可能包含多行 SSE，需要按换行缓冲。
- 工具调用参数会被拆成多个 delta，需要按 index 聚合。
- 服务端可能不发送 `[DONE]`，连接关闭时要补发 done。
- 心跳注释行以 `:` 开头，应跳过。
- 单个坏 JSON 事件不应终止整个流，记录告警后继续。

### Q10：爬虫为什么要手动处理重定向？

因为要在每一跳重新做 SSRF 校验。如果直接让 aiohttp 自动跟随，公网 URL 可能跳转到
`127.0.0.1` 或云厂商元数据地址。当前实现设置 `allow_redirects=False`，读取
`Location` 后用 `urljoin` 解析，再对下一跳重新解析 DNS 和校验 IP。

### Q11：SSRF 防护怎么做？

- 只允许 `http` 和 `https`。
- 拒绝 URL 中内嵌用户名密码。
- 解析主机名的全部 IP。
- 拒绝回环、私网、链路本地、保留地址和未指定地址。
- 每次重定向重新校验。
- 测试环境通过显式开关 `CRAWLER_ALLOW_PRIVATE_NETWORK` 放行本机地址。

### Q12：重试策略怎么设计？

使用指数退避加抖动：

```text
delay = min(base * 2^(attempt-1), max_delay) * (1 + random(-jitter, +jitter))
```

抖动避免大量任务在同一时刻重试造成惊群。429 优先使用服务端 `Retry-After`，并设上限。
403 和 404 不重试，因为重试通常不会改变结果；网络错误、429、5xx 才重试。

### Q13：为什么要按域名限速？

并发信号量限制的是进程总并发，不能防止对同一个站点瞬间打满。`HostRateLimiter`
为每个 hostname 保存上次请求时间，用异步锁保证检查与更新原子，从而控制同域名最小间隔。
这是工程礼貌，也是降低被封风险的基本手段。

### Q14：HTML 清洗为什么不用 lxml 或 markdownify？

为了减少重型依赖，课程环境可以零额外安装运行。当前用标准库 `HTMLParser` 构建轻量 DOM，
优先选择 `article`、`main`、`role=main`、`body` 作为正文根，删除脚本、导航、页头页脚、
广告、侧栏和隐藏节点，再递归渲染 Markdown。代价是复杂页面效果不如成熟正文提取库，
但逻辑透明，适合教学和二次修改。

### Q15：反爬页面怎么识别？

当前用两个信号组合：

- 正文长度很短。
- 标题或正文命中验证码、JavaScript 挑战、访问拦截等关键词。

命中后抛 `CRAWL_ANTI_BOT`，而不是把挑战页当正文写库。生产环境还应结合状态码、
响应头、DOM 特征和站点白名单。

### Q16：为什么要区分 SQLite 和 MySQL？

SQLite 零配置，适合本地实验和自动化测试；MySQL 支持多连接、连接池和正式部署。
两者都实现 `PageStore` 接口，业务层只调用 `initialize()`、`save_page()`、`close()`。
工厂根据 `STORAGE_BACKEND` 选择实现，切换不需要改爬虫或 Agent。

### Q17：UPSERT 的作用是什么？

同一 URL 可能被多次抓取。`url_hash` 是最终 URL 的 SHA-256 唯一键，插入时冲突则更新
正文、标题、状态码和抓取时间。这样数据库不会无限重复，同时保留最新内容。
`content_hash` 则可用于后续判断正文是否真的变化。

### Q18：为什么数据库操作要放到线程池？

`mysql-connector-python` 和 `sqlite3` 都是同步 API。直接在事件循环中调用会阻塞模型和
爬虫协程。项目用 `asyncio.to_thread()` 把阻塞操作移出事件循环，SQLite 再用线程锁
串行化同一连接上的写入。

### Q19：Session 为什么放在内存？

这是最小版本的有意取舍：单机实验不需要额外基础设施，内存实现足够展示上下文和工具轨迹。
生产环境可以把 `SessionManager` 替换为 Redis 或 MySQL 实现，Agent 只依赖
`create()` 和 `get()` 接口，不需要改主循环。

### Q20：tracing 记录了什么？

每个任务一个 JSONL 文件，记录：

- `agent.turn.started` / `agent.turn.completed` / `agent.turn.cancelled`
- 每轮完整 `model.prompt`
- 每轮 `model.response`，包括工具调用和 token 用量
- `tool.call` 的模型原始参数
- `tool.result` 的文本、结构化数据和耗时
- `exception` 的异常类型、消息和 details

JSONL 的好处是追加写简单、可被 `jq` 或日志系统逐行消费，也方便回放一次任务。

### Q21：如何避免日志泄露 API Key？

密钥只从环境变量读取，不进入 prompt。tracing 写入前递归处理 payload，对键名包含
`api_key`、`authorization`、`password`、`secret`、`token` 的字段统一替换为
`***REDACTED***`。这是保守策略，可能连 `max_tokens` 也遮蔽，但优先保证不泄露。

### Q22：为什么 Agent 循环里工具是顺序执行？

当前模型一轮可能请求多个工具。顺序执行便于按域名限速、保持轨迹顺序、简化错误处理。
如果未来需要并行，可以在注册中心增加批量执行接口，用 `asyncio.gather()` 并限制并发，
同时要处理部分成功和取消传播。

### Q23：Pydantic 在项目里承担什么角色？

它是整个项目的契约层：

- `Settings` 校验环境变量和范围。
- `ModelRequest` / `ModelResponse` 校验模型协议。
- 工具参数模型生成 JSON Schema 并执行运行时校验。
- `AgentRunResult` 保证 API 输出稳定。
- `CrawlPage` 和 `PageRecord` 保证抓取与存储字段一致。

好处是错误在边界处暴露，而不是在深层逻辑里出现 `KeyError` 或类型混淆。

### Q24：如果模型返回的 tool_calls 参数不是合法 JSON 怎么办？

适配器不会直接崩溃，而是把 `arguments` 置为空字典并保留 `raw_arguments` 原文。
注册中心随后用 Pydantic 校验，失败时返回 `TOOL_VALIDATION_ERROR`，模型可以根据字段错误
重新发起调用。这样把“模型格式问题”变成可恢复对话，而不是进程异常。

### Q25：这个项目和直接写一个爬虫脚本有什么区别？

爬虫脚本只解决“抓一个页面”。这个项目解决的是“让模型决定抓什么、抓完怎么继续推理”，
并且把模型协议、工具发现、参数校验、超时重试、会话轨迹、持久化和入口都拆成了可测试模块。
它更接近一个可扩展的 Agent 运行时，而不是一次性脚本。

### Q26：如何评估这个项目的效果？

建议固定 20 到 50 个 URL 做回归集，记录：

- 任务成功率
- 工具调用成功率
- 平均和 P95 任务耗时
- 模型 token 成本
- 反爬命中率
- 存储成功率

不要只报告“能跑通一个例子”。有固定评测集、错误分布和长尾耗时，才更像工程项目。

### Q27：如果要把这个项目做成生产系统，下一步做什么？

优先做四件事：

1. 会话和限流状态外置到 Redis，支持多实例。
2. 引入任务队列和幂等键，支持重试、削峰和任务查询。
3. 增加 robots.txt、站点白名单和更细的权限控制。
4. 增加指标、告警和固定评测集，持续观察成功率与成本。

## 5. 面试时的演示顺序

1. 先跑 `python -m unittest discover -s tests -v`，确认当前全部用例通过。
2. 再跑 `python examples/mock_demo.py`，展示无 API Key 的完整链路。
3. 打开 `logs/runs/{session_id}.jsonl`，讲清 prompt、工具调用和结果如何串联。
4. 打开 `harness_agent/core/agent.py`，讲主循环和两层超时。
5. 打开 `harness_agent/tools/crawler.py`，讲重试、限速、重定向和 SSRF。
6. 打开 `harness_agent/storage/mysql_store.py`，讲连接池、参数化 SQL 和 UPSERT。

## 6. 可以主动说明的不足

- `robots.txt` 只预留配置，尚未实现解析。
- TUI 已接入流式输出，CLI 和 FastAPI 尚未提供 SSE 接口。
- 会话保存在内存，进程重启会丢失。
- HTML 清洗是规则式实现，复杂页面效果有限。
- 反爬识别是启发式，不是通用风控对抗。

主动说明边界比声称“生产级”更可信。面试官更关心你是否知道取舍和下一步怎么改。
