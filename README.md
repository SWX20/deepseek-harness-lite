# DeepSeek Harness Lite

[![CI](https://github.com/SWX20/deepseek-harness-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/SWX20/deepseek-harness-lite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

一个用于课程实验和求职展示的**简化版 DeepSeek Harness Core + 网页调研 Agent**。

项目不是 DeepSeek 官方 harness 的复制品，而是按公开的 Agent 工程思路自研的最小实现：
模型适配器负责“会说话”，工具注册中心负责“会用手”，Agent 主循环负责“想一步、做一步”，
Session 和 tracing 负责“可回放”，存储层负责“把结果留下来”。

核心代码全部使用 Python 3.10+、asyncio、aiohttp、Pydantic、loguru，不依赖 LangChain
等重型框架。默认使用 SQLite 零配置运行，生产持久化可切换到 MySQL。

## 1. 项目定位

这个项目解决的问题是：

1. 用户在 TUI 中连续输入问题，消息保存在当前 AgentSession 中。
2. Agent 把对话交给 DeepSeek，模型按需调用 `websearch` 搜索或 `web_fetch` 读取 URL。
3. 网页读取复用 crawler 的重定向、安全校验、限速、重试和 HTML 清洗。
4. 搜索结果/清洗后的正文回填给模型，模型继续决策并输出中文答复。
5. CLI 会话和工具调用写入 JSONL tracing；只有 `crawl_webpage` 才按配置持久化页面。

项目刻意保持“能看懂、能改、能讲清楚”，没有引入复杂的编排框架、消息队列或微服务。

## 2. 功能清单

- 模型适配器：抽象基类 + DeepSeek 默认实现 + 任意 OpenAI 兼容接口 + 离线 Mock。
- 流式与非流式：`complete()` 非流式调用，`stream()` SSE 流式调用，`aggregate_stream()` 聚合流式结果。
- 图片附件：Runner 提示词中的 Markdown 图片链接会转换为 Chat Completions 图像输入块；服务端模型需支持视觉输入。
- 参数校验：配置、请求、响应、工具参数、工具返回值全部使用 Pydantic。
- 工具注册中心：装饰器注册、`pkgutil + importlib` 自动发现、自动生成 JSON Schema。
- 工具 preset：按 `TOOL_PRESET` 限制模型可见、可执行的工具集合。
- Agent 主循环：模型决策 -> 工具调用 -> 结果回填 -> 再决策 -> 最终答案。
- 网页搜索：百度千帆 AI、Bing、Firecrawl 与可选 Tavily（DuckDuckGo 保留兼容）后端并行搜索，使用 RRF 排名融合、URL 去重并标注来源。
- 网页读取：`web_fetch` 复用受 URL 安全策略保护的 crawler，读取指定页面但不持久化。
- 循环保护：最大模型轮数、单工具超时、整个任务硬超时。
- 网页爬虫：UA 轮换、请求超时、指数退避重试、逐跳重定向、按域名限速、并发上限。
- HTML 清洗：去除脚本、导航、页头页脚、广告、侧栏和隐藏节点，转换为 Markdown。
- 安全防护：仅允许 HTTP/HTTPS，拒绝内嵌凭证，DNS 解析后拒绝内网地址，防止 SSRF。
- 会话管理：任务和 CLI 多轮聊天使用独立 `session_id`，保存对话上下文和工具轨迹。
- 日志追踪：应用日志 `logs/app.log`，每任务独立 `logs/runs/{session_id}.jsonl`。
- 持久化：默认 SQLite，支持 MySQL 连接池和 UPSERT 建表脚本。
- 入口：面试演示网页、交互式终端 TUI、命令行 CLI 和 FastAPI 接口。
- Runner：使用 `dsh --baseurl <地址> --key <凭据> prompt "<完整提示词>"` 执行单题并输出标记包裹的 JSON 结果和绝对路径 JSONL trace；脱敏调试轨迹另外保存在 `HARNESS_BENCH_HOME/debug-traces`（默认 `~/.harness-bench/runner/debug-traces`）；原交互式终端命令为 `dsh-tui`。
- 测试：标准库 `unittest`，无需 pytest 也能运行。

## 3. 目录结构

```text
deepseek-harness-lite/
├── harness_agent/
│   ├── __init__.py
│   ├── bootstrap.py                 # 依赖装配：配置、模型、工具、存储、Agent
│   ├── config.py                    # Pydantic 配置与 .env 加载
│   ├── core/
│   │   ├── __init__.py
│   │   ├── adapter.py               # 模型适配器抽象基类
│   │   ├── agent.py                 # Agent 主循环、步数与超时控制
│   │   ├── exceptions.py            # 分层异常体系
│   │   ├── presets.py               # 工具 preset 与 allowlist
│   │   ├── registry.py              # 工具注册中心与自动发现
│   │   ├── schemas.py               # 消息、工具调用、请求响应模型
│   │   ├── session.py               # 任务会话与内存会话管理
│   │   └── tracing.py               # loguru 日志与 JSONL tracing
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── deepseek.py              # DeepSeek 官方接口适配器
│   │   ├── mock.py                  # 离线确定性 Mock 模型
│   │   └── openai_compatible.py     # OpenAI 风格 HTTP/SSE 实现
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── base.py                  # ToolResult 重导出
│   │   ├── crawl_tool.py            # crawl_webpage 工具插件
│   │   ├── crawler.py               # 异步爬虫核心
│   │   ├── websearch.py             # 搜索后端兼容入口与融合服务
│   │   ├── websearch_tool.py        # websearch 工具插件
│   │   ├── web_fetch_tool.py        # web_fetch 工具插件
│   │   └── write_file_tool.py       # 文件写入工具插件
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── base.py                  # PageStore 抽象与 PageRecord
│   │   ├── factory.py               # SQLite/MySQL 工厂
│   │   ├── mysql_store.py           # MySQL 连接池实现
│   │   ├── schema.sql               # MySQL 建表脚本
│   │   └── sqlite_store.py          # SQLite 零配置实现
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── html_extract.py          # HTML 清洗与 Markdown 转换
│   │   ├── link_check.py            # 回答引用链接可用性检查
│   │   ├── retry.py                 # 指数退避与抖动
│   │   └── url_guard.py             # URL 规范化、重定向和 SSRF 校验
│   └── entry/
│       ├── __init__.py
│       ├── api.py                   # FastAPI 极简接口
│       ├── cli.py                   # 命令行入口
│       ├── runner.py                # 非交互式评测 Runner
│       └── tui.py                   # 交互式终端入口
│   └── web/
│       ├── demo.html                # 面试演示页面
│       ├── demo.css                 # 页面样式
│       ├── demo.js                  # 事件流与页面交互
│       └── sample.html              # 可被 Agent 抓取的内置样例
├── examples/
│   └── mock_demo.py                 # 无 API Key 的完整离线演示
├── scripts/
│   ├── init_db.py                   # 初始化 SQLite/MySQL 表结构
│   ├── run_api.ps1
│   ├── run_api.sh
│   ├── run_cli.ps1
│   ├── run_cli.sh
│   ├── run_demo.ps1
│   ├── run_demo.sh
│   ├── run_tests.ps1
│   └── run_tests.sh
├── tests/
│   ├── __init__.py
│   ├── helpers.py                   # 本地 HTTP 服务与脚本化模型
│   ├── test_adapter.py
│   ├── test_agent.py
│   ├── test_api.py
│   ├── test_crawler.py
│   ├── test_end_to_end.py
│   ├── test_html_extract.py
│   ├── test_link_check.py
│   ├── test_presets.py
│   ├── test_registry.py
│   ├── test_runner.py
│   ├── test_search_depth.py
│   ├── test_session.py
│   ├── test_storage.py
│   ├── test_tui.py
│   ├── test_url_guard.py
│   ├── test_web_fetch_tool.py
│   └── test_websearch.py
├── docs/
│   └── INTERVIEW.md                 # 面试原理与高频问答
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions 自动测试
├── LICENSE
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 4. 架构说明

### 4.1 文字架构图

```text
用户
  │
  ├── CLI ───────────────┐
  │                      │
  └── FastAPI /tasks ────┤
                         ▼
                  bootstrap.build_runtime_async
                         │
        ┌────────────────┼─────────────────┐
        ▼                ▼                 ▼
   ModelAdapter     ToolRegistry      PageStore
   (DeepSeek/       (websearch/       (SQLite/MySQL)
    OpenAI/Mock)     web_fetch/
                     crawl_webpage)
        │                │                 │
        └────────┬───────┴────────┬────────┘
                 ▼                ▼
              Agent           TraceRecorder
         (决策-工具循环)     (app.log + JSONL)
                 │
                 ▼
           AgentRunResult
   (answer/session_id/success/iterations)
```

### 4.2 一次任务的调用链

1. `entry/cli.py` 或 `entry/api.py` 加载 `Settings`。
2. `bootstrap.py` 创建模型适配器、工具注册中心、爬虫服务、存储和 `SessionManager`。
3. `Agent.run()` 创建独立 `AgentSession`，写入系统提示词和用户任务。
4. 每轮把 `messages` 和自动生成的工具 JSON Schema 发给模型。
5. 模型返回一个或多个 `tool_calls` 时，注册中心用 Pydantic 校验参数，并发执行同一批工具调用。
6. 工具结果按模型请求顺序以 `role=tool` 消息回填，模型进入下一轮决策。
7. 模型不再请求工具时输出最终答案，任务状态更新为 `completed`。
8. 全过程写入 `logs/runs/{session_id}.jsonl`；仅 `crawl_webpage` 按配置持久化网页正文。

### 4.3 分层与解耦

- `core/` 不 import 具体模型、具体爬虫和具体数据库。
- `adapters/` 只关心模型协议，不关心 Agent 如何循环。
- `tools/` 只关心工具行为，通过 `ToolContext.services` 获取依赖。
- `storage/` 只关心页面记录，不关心抓取过程。
- `bootstrap.py` 是唯一装配点，CLI 和 FastAPI 共用同一套依赖关系。

### 4.4 工具 preset

`TOOL_PRESET` 选择一组允许 Agent 使用的工具。启动时先发现 `harness_agent.tools`
中的插件，再按 preset 中的工具名收窄注册表；未启用的工具既不会出现在发给模型的
JSON Schema 中，也无法被 Agent 执行。preset 引用不存在的工具会在启动时明确报错。

当前内置 `research` preset 启用 `websearch`、`web_fetch` 和 `crawl_webpage`。新增工具后，在
`harness_agent/core/presets.py` 为对应 preset 加入工具名即可控制其是否启用。

## 5. 安装

### 5.1 环境要求

- Python 3.10 或更高版本。
- Windows、Linux、macOS 均可。
- 使用 MySQL 时需要可访问的 MySQL 8.x 服务。
- 使用真实 DeepSeek 时需要网络和 API Key。

### 5.2 创建虚拟环境

Windows PowerShell：

```powershell
cd deepseek-harness-lite
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS：

```bash
cd deepseek-harness-lite
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果只运行核心和 SQLite，最小依赖是：

```bash
pip install "aiohttp>=3.9,<4" "pydantic>=2.7,<3" "python-dotenv>=1.0,<2" "loguru>=0.7,<1"
```

### 5.3 配置 .env

```powershell
Copy-Item .env.example .env
```

然后编辑 `.env`，至少填写：

```dotenv
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=你的真实密钥
```

没有 API Key 时，使用 Mock 模式先验证工程链路：

```dotenv
LLM_PROVIDER=mock
```

`mock` 模式不会调用真实大模型，只根据任务中的 URL 触发一次爬虫，然后返回
带 `[MOCK 模式摘要]` 标记的确定性结果。它用于测试装配、工具调用、tracing 和存储，
不能代替真实模型质量评估。

### 5.4 初始化数据库

SQLite 默认无需手工建库：

```powershell
python scripts/init_db.py
```

使用 MySQL 时，先执行 `harness_agent/storage/schema.sql`，或在有权限的账号下运行：

```bash
mysql -u root -p < harness_agent/storage/schema.sql
```

再修改 `.env`：

```dotenv
STORAGE_BACKEND=mysql
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=harness
MYSQL_PASSWORD=你的数据库密码
MYSQL_DATABASE=harness_agent
```

## 6. 启动方式

### 6.1 命令行聊天（DSH 最小形态）

配置 `.env` 中的 `DEEPSEEK_API_KEY` 后运行：

```bash
.venv/bin/python -m harness_agent.entry.tui
# 如果已通过 pip install -e . 安装，也可以运行：
.venv/bin/dsh
```

直接输入自然语言可进行多轮对话；每轮共享同一个 session 与消息历史。输入
`/search DeepSeek tool calling` 先调用 `websearch`，摘要足够时直接回答；需要核验时再调用
`web_fetch` 读取最相关的一条页面，最多尝试一次。每轮请求都会注入当前日期时间，
时间敏感搜索可按近一天、一周、一个月或一年筛选结果。输入
`/fetch https://example.com` 请求模型调用 `web_fetch` 读取指定页面。`/reset`
新建对话，`/help` 查看帮助，`/quit` 退出。搜索默认使用百度千帆 AI 搜索，
需要在 `.env` 中配置 `BAIDU_SEARCH_API_KEY`。
TUI 会实时显示模型轮次、工具调用、搜索后端状态、抓取状态和耗时；完整事件仍写入
`logs/runs/{session_id}.jsonl`。输入、启动配置和最终回答使用自适应宽度的终端卡片显示，
长回答会按中英文显示宽度自动换行。
启动面板会显示 DSH-01 小机器人；待机、搜索、读取、完成和失败使用不同表情，
工具进度和回答区也使用对应的彩色状态行。
搜索整体不可用时，Agent 会停止重试，基于已有摘要和模型知识给出回答，并明确标注
未联网核实、信息可能过期。
`websearch` 会自动预读最相关页面的正文；工具型回答生成后还会执行一次事实核验，
修正缺少来源支持或与工具结果冲突的陈述，TUI 会显示核验状态和修订后的回答。
输出前还会并发检查回答中的链接，只保留跟随重定向后返回 `2xx/3xx` 的地址；
失效链接会被移除，回答缺少可用来源时会从已执行的工具结果中补充可访问来源。
开启链接校验时，TUI 会在校验完成后一次性显示最终回答，避免失效地址先写入终端。
需要多后端融合时，在 `.env` 中配置 `WEBSEARCH_BACKENDS=baidu,bing,tavily` 和
`TAVILY_API_KEY`；后端并行请求，按 Reciprocal Rank Fusion（RRF）融合并按规范化 URL
去重。宽泛问题会并发执行最多 3 组互补查询，默认合并返回 8 条结果；每个补充查询都会
对配置的后端发起额外请求。单一请求失败时保留其他结果并标记失败项；所有后端失败会
明确返回工具错误。
核心机制是模型适配器、工具注册中心、preset allowlist、会话消息历史和 Agent 工具调用循环。
工具先自动发现，再由 `research` preset 决定模型可见和允许执行的工具。模型发回
`tool_calls` 后，Agent 校验参数、执行工具、把 `role=tool` 结果追加到同一会话，
然后继续请求模型生成答复。`web_fetch` 复用 crawler 的重定向、响应大小限制和 SSRF 防护，
但不写入网页存储；`crawl_webpage` 保留持久化用途。

### 6.2 单次命令行任务

真实模型：

```powershell
python -m harness_agent.entry.cli "帮我抓取 shturl.cc/ogLMN 并总结内容"
```

离线 Mock：

```powershell
python -m harness_agent.entry.cli "帮我抓取 shturl.cc/ogLMN 并总结内容" --provider mock
```

只验证 Agent 装配、不写数据库：

```powershell
python -m harness_agent.entry.cli "总结 https://example.com" --provider mock --no-storage
```

脚本方式：

```powershell
.\scripts\run_cli.ps1 "帮我抓取 shturl.cc/ogLMN 并总结内容"
.\scripts\run_cli.ps1 "总结 https://example.com" -Provider mock
```

CLI 输出 JSON，退出码约定：

- `0`：任务成功。
- `2`：Agent 执行完成但业务失败，例如网页 404、模型输出空答案。
- `1`：配置、装配或程序级异常。

### 6.3 FastAPI

```powershell
python -m harness_agent.entry.api
```

接口：

```bash
curl http://127.0.0.1:8080/health

curl -X POST http://127.0.0.1:8080/tasks \
  -H "Content-Type: application/json" \
  -d "{\"task\":\"帮我抓取 https://example.com 并总结内容\"}"

curl http://127.0.0.1:8080/sessions/你的session_id
```

配置 `API_AUTH_TOKEN` 后，`/tasks` 和 `/sessions/{id}` 需要携带
`Authorization: Bearer <token>` 或 `X-API-Key: <token>`；`/health` 保持公开。
在同一时间执行的任务达到 `API_MAX_CONCURRENT_TASKS` 后，最多允许
`API_MAX_QUEUED_TASKS` 个请求排队，超出时返回 503。

`/tasks` 返回结构化的 `AgentRunResult`；任务失败时 HTTP 仍为 200，调用方应检查
`success` 字段。`/sessions/{id}` 默认只返回会话元数据和工具摘要，加上
`?include_content=true` 才返回完整消息与正文。会话仍保存在进程内存，进程重启后会丢失。

### 6.4 面试演示页

默认以 Mock 稳定模式启动，不需要 API Key：

```powershell
.\scripts\run_demo.ps1
```

Linux/macOS：

```bash
./scripts/run_demo.sh
```

打开 `http://127.0.0.1:8080/demo`。内置样例会真实执行网页抓取、HTML 清洗、
SQLite 持久化、工具回填和 JSONL tracing，并在页面实时显示模型轮次、工具耗时、
最终回答和来源。

使用真实 DeepSeek：

```powershell
.\scripts\run_demo.ps1 -Real
```

也可以在启动前设置 `LLM_PROVIDER=deepseek`。配置 `API_AUTH_TOKEN` 后，页面右上角
的凭证按钮用于保存当前浏览器会话内的 Token。服务启动后，根路径 `/` 会自动跳转到
`/demo`，`/demo/sample` 提供内置文章页。

远程服务器展示时，需要显式设置 `API_HOST=0.0.0.0`，并同时配置
`API_AUTH_TOKEN`，避免公开的 Demo 执行接口被未授权调用。

## 7. 测试教程

### 7.1 运行全部测试

```powershell
python -m unittest discover -s tests -v
```

或：

```powershell
.\scripts\run_tests.ps1
```

测试使用本地临时 HTTP 服务和 Mock 模型，不需要真实 API Key、外网或 MySQL。

### 7.2 单独测试各模块

模型适配器：

```powershell
python -m unittest tests.test_adapter -v
```

Agent 循环：

```powershell
python -m unittest tests.test_agent -v
```

爬虫工具：

```powershell
python -m unittest tests.test_crawler tests.test_html_extract tests.test_url_guard -v
```

工具注册中心：

```powershell
python -m unittest tests.test_registry -v
python -m unittest tests.test_presets -v
```

网页搜索：

```powershell
python -m unittest tests.test_websearch -v
python -m unittest tests.test_web_fetch_tool -v
```

持久化：

```powershell
python -m unittest tests.test_storage -v
```

端到端：

```powershell
python -m unittest tests.test_end_to_end -v
```

### 7.3 离线完整演示

`examples/mock_demo.py` 会启动一个临时本地网页，使用 Mock 模型自动调用爬虫、
写入 SQLite、输出 tracing 路径和最终摘要。无需 API Key，也无需外网。

```powershell
python examples/mock_demo.py
```

## 8. 配置项

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_PROVIDER` | `deepseek` | `deepseek`、`openai_compatible`、`mock` |
| `LLM_MODEL` | `deepseek-chat` | DeepSeek 对话模型名 |
| `LLM_TEMPERATURE` | `0.2` | 采样温度，范围 0 到 2 |
| `LLM_MAX_TOKENS` | `2048` | 单次最大输出 token |
| `LLM_TIMEOUT_SECONDS` | `60` | 模型 HTTP 超时 |
| `LLM_MAX_RETRIES` | `2` | 模型 429/5xx/网络错误重试次数 |
| `AGENT_MAX_STEPS` | `7` | 最大模型决策轮数 |
| `AGENT_TIMEOUT_SECONDS` | `120` | 整个任务硬超时 |
| `AGENT_MAX_CONTEXT_CHARS` | `48000` | 发给模型的历史字符预算，超出后按完整轮次裁剪 |
| `AGENT_MAX_SEARCH_CALLS` | `3` | 单轮任务最多执行的搜索调用次数 |
| `AGENT_MAX_FETCH_CALLS` | `3` | 单轮任务最多执行的网页读取次数 |
| `AGENT_VERIFY_ANSWERS` | `true` | 工具型回答是否执行事实核验 |
| `AGENT_VERIFY_MIN_CHARS` | `120` | 短于该长度的回答跳过核验 |
| `AGENT_VERIFY_LINKS` | `true` | 输出前检查回答中的链接是否可访问 |
| `AGENT_LINK_CHECK_TIMEOUT_SECONDS` | `5` | 单个链接的检查超时 |
| `AGENT_LINK_CHECK_CONCURRENCY` | `4` | 同时检查的链接数量 |
| `AGENT_LINK_CHECK_CACHE_TTL_SECONDS` | `600` | 可访问链接结果的缓存时间，0 表示禁用 |
| `AGENT_LINK_CHECK_CACHE_SIZE` | `256` | 可访问链接结果最多缓存的条目数 |
| `SESSION_MAX_COUNT` | `200` | 内存会话数量上限 |
| `SESSION_TTL_SECONDS` | `7200` | 会话空闲回收时间 |
| `TOOL_PRESET` | `research` | 启用的工具集合 |
| `WEBSEARCH_BACKENDS` | `baidu` | 搜索后端列表：`baidu`、`bing`、`duckduckgo`、`firecrawl`、`tavily` |
| `TAVILY_API_KEY` | 空 | 启用 Tavily 时必需 |
| `WEBSEARCH_TIMEOUT_SECONDS` | `15` | 每个搜索后端的独立请求超时 |
| `WEBSEARCH_MAX_RETRIES` | `2` | 搜索后端 429/5xx/网络错误重试次数 |
| `WEBSEARCH_RETRY_BASE_DELAY_SECONDS` | `0.5` | 搜索重试的基础退避秒数 |
| `WEBSEARCH_CACHE_TTL_SECONDS` | `300` | 相同查询的缓存时间，0 表示禁用 |
| `WEBSEARCH_CACHE_SIZE` | `128` | 搜索缓存最多保留的查询数 |
| `WEBSEARCH_MAX_PER_DOMAIN` | `2` | 融合结果中同一域名最多保留的条数 |
| `WEBSEARCH_PREFETCH_RESULTS` | `2` | 搜索后自动预读的结果数，0 表示关闭 |
| `WEBSEARCH_PREFETCH_TIMEOUT_SECONDS` | `4` | 单个预读页面的超时 |
| `WEBSEARCH_PREFETCH_MAX_CHARS` | `3000` | 预读页面回填的最大字符数 |
| `CRAWLER_TIMEOUT_SECONDS` | `15` | 单次网页请求超时 |
| `CRAWLER_MAX_RETRIES` | `3` | 网页网络错误与 5xx 重试次数 |
| `CRAWLER_MAX_CONCURRENCY` | `8` | 进程内网页并发上限 |
| `CRAWLER_HOST_INTERVAL_SECONDS` | `1.0` | 同域名最小请求间隔 |
| `CRAWLER_MAX_REDIRECTS` | `5` | 最大重定向跳数 |
| `CRAWLER_MAX_BYTES` | `2097152` | 单页最大响应体 2 MiB |
| `CRAWLER_MAX_CHARS` | `12000` | 回填模型的正文上限 |
| `CRAWLER_CACHE_TTL_SECONDS` | `300` | 已抓取页面的缓存时间 |
| `CRAWLER_CACHE_SIZE` | `64` | 页面缓存最多保留的条目数 |
| `CRAWLER_ALLOW_PRIVATE_NETWORK` | `false` | 是否允许访问内网，仅测试可开 |
| `CRAWLER_RESPECT_ROBOTS` | `false` | 合规开关，当前版本仅预留 |
| `STORAGE_BACKEND` | `sqlite` | `sqlite` 或 `mysql` |
| `STORAGE_REQUIRED` | `false` | 存储失败是否让任务失败 |
| `API_MAX_CONCURRENT_TASKS` | `4` | FastAPI 同时执行的 Agent 任务上限 |
| `API_MAX_QUEUED_TASKS` | `16` | 并发满后允许排队的任务数，0 表示立即拒绝 |
| `API_AUTH_TOKEN` | 空 | 可选 API Token，为空时不启用鉴权 |

## 9. MySQL 持久化

默认使用 SQLite，适合课程实验和单机演示。切换 MySQL 只需改 `.env`，业务代码不变。

`pages` 表关键字段：

- `url_hash`：最终 URL 的 SHA-256，唯一键，避免同一页面重复插入。
- `content_hash`：正文 SHA-256，用于后续判断内容是否变化。
- `markdown`：清洗后的正文。
- `fetched_at`、`elapsed_ms`、`user_agent`：抓取审计信息。

`task_runs` 表用于后续指标看板扩展，当前最小版本预留但未强制写入。

## 10. 工程指标口径

README 中的指标分为“已配置能力”和“待实测指标”，避免把目标值写成实测值。

已配置能力：

- 单进程网页并发上限：默认 8，可通过 `CRAWLER_MAX_CONCURRENCY` 调整。
- FastAPI Agent 并发上限：默认 4，可通过 `API_MAX_CONCURRENT_TASKS` 调整。
- FastAPI 排队上限：默认 16，可通过 `API_MAX_QUEUED_TASKS` 调整。
- 网页请求超时：默认 15 秒。
- 网页重试：默认 3 次，指数退避，带抖动。
- 搜索缓存：默认 300 秒，LRU 128 条，可通过 `WEBSEARCH_CACHE_*` 调整。
- 页面缓存：默认 300 秒，LRU 64 条，可通过 `CRAWLER_CACHE_*` 调整。
- 单轮工具预算：默认最多 2 次搜索、2 次网页读取，超出后基于已有结果收尾。
- 模型重试：默认 2 次，支持 `Retry-After`。
- 单任务最大决策轮数：默认 5 轮。
- 单任务硬超时：默认 90 秒。
- 自动化测试：使用标准库 `unittest`；运行 `python -m unittest discover -s tests -v` 查看当前测试结果。

建议在实验报告中实测并记录：

- 任务成功率 = 成功任务数 / 总任务数。建议用 20 到 50 个固定 URL 做回归集。
- 平均任务耗时 = 总耗时 / 任务数，分别记录模型耗时和爬虫耗时。
- 工具调用成功率 = 成功工具调用数 / 工具调用总数。
- 反爬命中率 = `CRAWL_ANTI_BOT` 次数 / 总抓取次数。
- 存储成功率 = 成功写入数 / 成功抓取数。
- P95 任务耗时：按排序后第 95 百分位统计，比平均值更能暴露长尾。

## 11. 错误处理矩阵

| 场景 | 行为 |
| --- | --- |
| 网页 403 | 抛 `CRAWL_FORBIDDEN`，不盲目重试 |
| 网页 404 | 抛 `CRAWL_NOT_FOUND`，不重试 |
| 网页 429 | 读取 `Retry-After`，指数退避重试 |
| 网页 5xx | 指数退避重试，耗尽后返回结构化错误 |
| DNS/连接/读取超时 | 分类为网络错误并重试 |
| 验证码/JS 挑战页 | 检测关键词和短正文，抛 `CRAWL_ANTI_BOT` |
| 非 HTML 内容 | 抛 `CRAWL_UNSUPPORTED_CONTENT`，为 PDF 工具留扩展点 |
| 内网 URL | SSRF 校验拒绝，抛 `CRAWL_BLOCKED_URL` |
| 工具参数错误 | Pydantic 校验失败，错误回填给模型 |
| 工具执行异常 | 包装成 `ToolError`，模型可调整策略 |
| 模型 429 | 抛 `MODEL_RATE_LIMIT`，按退避重试 |
| 模型 5xx/网络错误 | 重试后抛 `MODEL_ERROR` |
| 模型响应结构错误 | 抛 `MODEL_RESPONSE_ERROR`，不盲目重试 |
| 超过最大轮数 | 抛 `AGENT_MAX_STEPS`，返回失败结果 |
| 超过任务硬超时 | 取消任务并抛 `AGENT_TIMEOUT` |
| 存储失败 | 默认降级继续返回正文；`STORAGE_REQUIRED=true` 时任务失败 |

## 12. 安全设计

- API Key 只从 `.env` 或系统环境变量读取，源码和日志不硬编码密钥。
- tracing 对 `api_key`、`authorization`、`password`、`secret`、`token` 等字段做遮蔽。
- 网页工具只允许 `http` 和 `https`，拒绝 `file://` 等协议。
- 拒绝 URL 中内嵌用户名密码，例如 `https://user:pass@host`。
- 解析 DNS 后拒绝回环、私网、链路本地和保留地址，降低 SSRF 风险。
- 每次重定向都重新做 URL 安全校验，避免公网地址跳转到内网。
- 限制响应体大小和回填正文字符数，防止内存和上下文被恶意页面撑爆。
- 网页正文被视为不可信外部数据，系统提示词明确禁止执行网页中的指令。

## 13. 扩展新工具

新增工具只需要在 `harness_agent/tools/` 下增加模块，并写一个带装饰器的异步函数：

```python
from pydantic import BaseModel, Field
from harness_agent.core.registry import ToolContext, tool


class SearchArgs(BaseModel):
    """搜索工具参数。"""

    query: str = Field(min_length=1, max_length=200)


@tool(name="search_web", description="搜索公开网页并返回摘要", timeout_seconds=30)
async def search_web(args: SearchArgs, context: ToolContext):
    """具体搜索实现。"""
    ...
```

注册中心会自动发现模块、生成 JSON Schema，并把工具描述加入下一轮模型请求。
然后还要把工具名加入 `harness_agent/core/presets.py` 中需要启用它的 preset；
否则虽然插件被发现，但不会暴露给模型或允许执行。不需要修改 Agent 主循环。

## 14. 已知边界

- `CRAWLER_RESPECT_ROBOTS` 当前只是配置预留，尚未真正请求和解析 `robots.txt`。
- 百度千帆 AI 搜索需要配置 `BAIDU_SEARCH_API_KEY`；Bing 或 DuckDuckGo HTML 依赖运行环境能访问对应站点。某一后端超时时可配置其他后端作为补充，测试时使用本地模拟后端，无需真实外网或 Key。
- TUI 已接入流式输出，回答会逐字打印；CLI 和 FastAPI 仍使用非流式结果。
- 会话保存在进程内存，受 `SESSION_MAX_COUNT` 和 `SESSION_TTL_SECONDS` 约束，
  进程重启后 `/sessions/{id}` 无法恢复历史会话。
- 反爬识别基于正文长度和常见关键词，不能覆盖所有商业风控页面。
- HTML 清洗是规则式实现，复杂单页应用可能需要浏览器渲染或 Readability 类算法。
- 默认 SQLite 适合单机实验；多实例部署应改用 MySQL 并增加任务队列。

## 15. 常见报错

### `请先在 .env 中配置有效的 DEEPSEEK_API_KEY`

原因：`LLM_PROVIDER=deepseek` 但没有填写真实密钥。

处理：填写 `DEEPSEEK_API_KEY`，或临时使用 `--provider mock`。

### `工具自动发现失败，未找到 crawl_webpage`

原因：从错误目录启动，或 `harness_agent/tools` 包不完整。

处理：在项目根目录执行命令，确认 `harness_agent/tools/crawl_tool.py` 存在。

### `使用 MySQL 存储需要安装 mysql-connector-python`

原因：选择了 MySQL 后端但没有安装驱动。

处理：

```bash
pip install mysql-connector-python
```

### `MySQL 初始化失败`

原因：数据库未启动、账号密码错误、数据库不存在或网络不可达。

处理：先执行 `schema.sql`，检查 `MYSQL_HOST/PORT/USER/PASSWORD/DATABASE`。

### `CRAWL_BLOCKED_URL`

原因：目标 URL 解析到内网地址，或使用了非 HTTP/HTTPS 协议。

处理：生产环境保持 `CRAWLER_ALLOW_PRIVATE_NETWORK=false`；本地测试才临时开启。

### `CRAWL_ANTI_BOT`

原因：目标站点返回验证码、JavaScript 挑战或访问拦截页。

处理：换用公开可访问页面，降低请求频率，遵守站点条款；不要尝试绕过合法风控。

### `Agent 在 N 轮内未给出最终答案`

原因：模型连续请求工具但没有总结，或系统提示词不适配。

处理：提高 `AGENT_MAX_STEPS`，检查工具返回是否过长，优化系统提示词。

## 16. 优化方向

1. 增加 `robots.txt` 解析和缓存，完善合规抓取。
2. 增加搜索工具、文件读取工具、PDF 解析工具，形成工具生态。
3. 为 CLI 和 FastAPI 接入流式输出，FastAPI 使用 SSE。
4. 用 Redis 保存会话和分布式限流状态，支持多实例部署。
5. 增加任务队列和幂等键，避免重复抓取相同 URL。
6. 引入正文相似度去重和增量更新，利用 `content_hash` 做变更检测。
7. 增加 Prometheus 指标和结构化错误看板。
8. 增加浏览器渲染容器，处理强 JavaScript 页面。
9. 增加工具权限分级和人工确认机制，降低高风险工具误调用。
10. 建立固定评测集，持续统计成功率、P95 耗时和 token 成本。

## 17. 面试材料

完整的架构讲解、核心原理和高频问答见 [`docs/INTERVIEW.md`](docs/INTERVIEW.md)。

## 18. 交付清单

- 完整源码：`harness_agent/`、`tests/`、`examples/`、`scripts/`
- 依赖：`requirements.txt`、`pyproject.toml`
- 配置模板：`.env.example`
- MySQL 建表：`harness_agent/storage/schema.sql`
- 启动脚本：`scripts/run_cli.ps1`、`scripts/run_api.ps1`、`scripts/run_demo.ps1`、`scripts/run_tests.ps1` 及 `.sh` 版本
- 测试示例：`tests/` 下按模块拆分的 17 个测试文件
- 部署与测试文档：本 README
- 面试问答：`docs/INTERVIEW.md`
