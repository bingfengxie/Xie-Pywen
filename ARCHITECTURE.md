# Pywen 项目架构文档

> 本文档基于源码静态分析生成，描述 Pywen 的分层架构、启动流程、核心模块契约与数据流。
> 代码引用均带可点击路径，便于跳转核对。

---

## 1. 项目概览

Pywen 是一个**多 Agent、多 Provider 的可交互编码助手框架**。核心特征：

- **多 Agent**：内置 `pywen` / `claude` / `codex` 三种 Agent，各自有独立的 prompt、消息格式与工具集，通过 `--agent` 切换。
- **多 Provider**：LLM 调用通过适配器层抽象，支持 `openai`（含兼容服务）/ `anthropic` 两个 provider，OpenAI 适配器内又区分 `responses` 与 `chat` 两种 wire_api。
- **流式事件驱动**：Agent → CLI 之间通过 `AgentEvent` 流通信；LLM 适配器 → Agent 之间通过 `ResponseEvent` 流通信。双层事件流是整个框架的主线。
- **可插拔工具系统**：工具用 `@register_tool` 装饰器自注册，按 `providers` 白名单分发给不同 Agent，支持权限确认与 hooks 拦截。
- **交互/无头双模式**：`InteractiveSession`（REPL）与 `HeadlessRunner`（一次性 `-p`）共用同一套 `TurnRunner` + `EventPump`。

---

## 2. 目录结构

```
Pywen/
├── pywen/                      # 主包
│   ├── main.py                 # CLI 入口：argparse → 装配 → 运行
│   ├── agents/                 # Agent 层（见 §4）
│   │   ├── base_agent.py       # BaseAgent 抽象基类
│   │   ├── agent_manager.py    # Agent 生命周期/工厂/切换
│   │   ├── agent_events.py     # AgentEvent + Agent_Events 事件定义
│   │   ├── claude/             # ClaudeAgent（Anthropic provider）
│   │   ├── codex/              # CodexAgent（OpenAI responses wire_api）
│   │   ├── pywen/              # PywenAgent（OpenAI chat wire_api，默认）
│   │   └── research/           # GoogleResearchAgent（研究型）
│   ├── llm/                    # LLM 抽象层（见 §5）
│   │   ├── llm_client.py       # LLMClient：按 provider 选 adapter
│   │   ├── llm_basics.py       # LLMMessage/ToolCall/LLMResponse 等数据类
│   │   ├── llm_events.py       # ResponseEvent + LLM_Events
│   │   └── adapters/
│   │       ├── openai_adapter.py     # 支持 responses + chat
│   │       └── anthropic_adapter.py  # Anthropic messages API
│   ├── tools/                  # 工具层（见 §6）
│   │   ├── base_tool.py        # BaseTool 抽象 + ToolRiskLevel
│   │   ├── tool_manager.py     # TOOL_REGISTRY + @register_tool + ToolManager
│   │   └── *_tool.py           # 各具体工具
│   ├── config/                 # 配置层（见 §7）
│   │   ├── manager.py          # ConfigManager：YAML+CLI+ENV 合并
│   │   ├── config.py           # pydantic 模型（AppConfig/AgentConfig/...）
│   │   ├── token_limits.py     # TokenLimits.get_limit
│   │   └── pywen_config.example.yaml
│   ├── cli/                    # CLI 与运行时（见 §8）
│   │   ├── runtime.py          # InteractiveSession/HeadlessRunner/TurnRunner/EventPump
│   │   ├── cli_console.py      # 渲染 AgentEvent
│   │   ├── command_processor.py# 斜杠命令分发
│   │   └── commands/           # 各 /command 实现
│   ├── memory/                 # 上下文压缩（见 §9）
│   ├── hooks/                  # Hook 钩子系统（见 §10）
│   ├── skills/                 # Skill 加载/渲染（见 §10）
│   └── utils/                  # trajectory_recorder / session_stats / permission / token_counter
├── docs/                       # 既有文档（STRUCTURE.md / UML.md）
├── tests/                      # 测试
├── evaluation/                 # BFCL / SWE-bench 评测
├── pyproject.toml
└── ARCHITECTURE.md             # 本文档
```

---

## 3. 分层架构总览

```
┌──────────────────────────────────────────────────────────────┐
│  入口层   pywen/main.py        argparse → 装配组件 → 运行       │
├──────────────────────────────────────────────────────────────┤
│  运行时   cli/runtime.py       InteractiveSession/HeadlessRunner│
│          TurnRunner + EventPump  (AgentEvent 流 → CLI 渲染)    │
├──────────────────────────────────────────────────────────────┤
│  Agent   agents/               run() → AsyncGenerator[AgentEvent]│
│          BaseAgent ← {PywenAgent, ClaudeAgent, CodexAgent}    │
│          AgentManager: 工厂 + 切换 + 生命周期                   │
├──────────────────────────────────────────────────────────────┤
│  LLM     llm/                  astream_response()              │
│          LLMClient → {OpenAIAdapter, AnthropicAdapter}        │
│          (ResponseEvent 流 → Agent)                           │
├──────────────────────────────────────────────────────────────┤
│  工具    tools/                @register_tool 自注册           │
│          ToolManager.execute() ← hooks + 权限确认 + tool.execute│
├──────────────────────────────────────────────────────────────┤
│  配置/记忆/hooks/skills/utils   横切关注点                       │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. Agent 层

### 4.1 BaseAgent 抽象基类

[base_agent.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/base_agent.py)

```python
class BaseAgent(ABC):
    def __init__(self, config_mgr, cli, tool_mgr):
        self.conversation_history: List[LLMMessage] = []  # 通用对话历史
        self.trajectory_recorder = TrajectoryRecorder()
        self.config_mgr / self.cli / self.tool_mgr
        self.llm_client = LLMClient(self.config_mgr.get_active_agent())  # 按 active agent 建 adapter
        self.skills_prompt / self.project_prompt

    @abstractmethod
    async def run(self, user_message: str) -> AsyncGenerator[AgentEvent, None]: ...

    async def context_compact(self, mem, turn)   # 默认：压缩后 history 置为单条 summary
    def approx_token_count(self, text) -> int     # 启发式 token 估算（非精确）
    async def setup_tools_mcp(self)               # 同步 MCP servers 为本地工具
    async def aclose(self)                        # 关闭 MCP
```

契约：**`run()` 是异步生成器，产出 `AgentEvent`**，由上层 `EventPump` 消费。

### 4.2 AgentManager — 工厂 + 生命周期

[agent_manager.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/agent_manager.py)

- `init(name)` / `switch_to(name)`：懒初始化与切换，带 `asyncio.Lock`。
- `_create_agent(name)`：纯工厂，三选一：
  ```python
  if name == "pywen":  return PywenAgent(...)
  if name == "claude": return ClaudeAgent(...)
  if name == "codex":  return CodexAgent(...)
  ```
- `agent_run(prompt)`：透传 `current.run(prompt)` 事件流。
- `agent_context_compact(mem, turn)`：委托给当前 agent 的 `context_compact`。
- `create_sub_agent(name)`：创建子 agent（不替换 current），供 `task_tool` 等使用。
- `ExecutionState`：进程内取消状态（`cancel_event` + `current_task`）。

> 注意：`_normalize_name` 会去掉末尾 `agent` 后缀，所以 "claude" / "claudeagent" 等价。

### 4.3 三个具体 Agent 对比

| 维度 | PywenAgent | ClaudeAgent | CodexAgent |
|---|---|---|---|
| 文件 | [pywen_agent.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/pywen/pywen_agent.py) | [claude_agent.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/claude/claude_agent.py) | [codex_agent.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/codex/codex_agent.py) |
| provider | openai/compatible | anthropic | openai |
| wire_api | `chat`（硬编码） | anthropic messages | 由配置 `agent_config.wire_api` 决定 |
| 历史结构 | `List[LLMMessage]` | `List[LLMMessage]` | 自定义 `History`（Responses API input 格式） |
| 循环方式 | `while turn < max` 单方法 `_process_turn_stream` | 递归 `_query_recursive(depth)` | `while turn < max` + `_responses_event_process` |
| 工具调用事件 | `TOOL_CALL_READY` 一次性返回 list | `TOOL_CALL_READY` 逐个 | `TOOL_CALL_READY` 逐个 |
| 终止信号 | `finish_reason != "tool_calls"` → `task_complete` | 无 tool_calls → `task_complete` | 无 tool_calls → `task_complete` |
| MCP 工具 | `await setup_tools_mcp()` | 否 | 否 |
| 特色 | 沙箱/git 提示、环境感知 | system_reminder、context_manager、quota/topic 检测（已注释） | `openai_to_claude_tools` 格式转换、`update_plan` 工具 |

### 4.4 AgentEvent 事件体系

[agent_events.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/agent_events.py)

`Agent_Events` 常量（即 `AgentEvent.type` 取值）：

| 常量 | 值 | 含义 |
|---|---|---|
| `USER_MESSAGE` | `user.message` | 用户输入 |
| `LLM_STREAM_START` | `stream.start` | LLM 流开始 |
| `TEXT_DELTA` | `text.delta` | 文本增量 |
| `TEXT_DONE` | `text.done` | 文本结束 |
| `REASONING_DELTA/DONE` | `reasoning.*` | 推理过程（thinking） |
| `TOOL_CALL` | `tool.call` | 工具即将执行 |
| `TOOL_RESULT` | `tool.result` | 工具执行结果 |
| `TURN_TOKEN_USAGE` | `turn.token_usage` | 本轮 token 用量 |
| `TURN_COMPLETE` | `turn.complete` | 一轮（含工具调用）结束 |
| `TURN_MAX_REACHED` | `turn.max_reached` | 达到最大轮次 |
| `TASK_COMPLETE` | `task.complete` | 任务整体完成（终止信号） |
| `WAITING_FOR_USER` | `waiting.for_user` | 等待用户 |
| `ERROR` | `error` | 错误 |
| `USER_DEFINED` | `user_defined` | 自定义事件（ClaudeAgent 用它传 `assistant_response`） |

`AgentEvent` 是泛型 dataclass，提供 `user_message/text_delta/tool_call/tool_result/task_complete/error` 等静态工厂。

---

## 5. LLM 层

### 5.1 LLMClient — adapter 选择

[llm_client.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/llm/llm_client.py)

```python
class LLMClient:
    def __init__(self, cfg: AgentConfig):
        self._adapter = self._build_adapter(cfg)   # 按 cfg.provider 选

    @staticmethod
    def _build_adapter(cfg):
        if cfg.provider in ("openai", "compatible"):
            return OpenAIAdapter(api_key, base_url, default_model, wire_api=cfg.wire_api)
        elif cfg.provider == "anthropic":
            use_bearer = not cfg.model.model_name.lower().startswith("claude")  # 第三方用 Bearer
            return AnthropicAdapter(api_key, base_url, default_model, use_bearer_auth=use_bearer)
        raise ValueError(f"Unknown provider: {cfg.provider}")

    async def astream_response(self, messages, **params) -> AsyncGenerator[ResponseEvent, None]:
        # 透传 adapter.astream_response
```

> 仅异步流式真正实现；同步/非流式为占位。

### 5.2 ResponseEvent — LLM 事件体系

[llm_events.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/llm/llm_events.py)

`LLM_Events` 常量：

| 常量 | 值 | 由谁产生 |
|---|---|---|
| `REQUEST_STARTED` | `request.started` | 两 adapter |
| `ASSISTANT_DELTA` | `assistant.delta` | 两 adapter |
| `ASSISTANT_FINISHED` | `assistant.finished` | （常量存在，适配器未发） |
| `TOOL_CALL_DELTA` | `tool_call.delta` | 两 adapter（参数增量） |
| `TOOL_CALL_READY` | `tool_call.ready` | 两 adapter（参数定稿，准备执行） |
| `REASONING_DELTA/FINISHED` | `reasoning.*` | 两 adapter（thinking） |
| `TOKEN_USAGE` | `metrics.token_usage` | 两 adapter |
| `RESPONSE_FINISHED` | `response.finished` | 两 adapter（本次响应整体完成，data=最终响应对象） |
| `ERROR` | `error` | 两 adapter |

### 5.3 OpenAIAdapter

[openai_adapter.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/llm/adapters/openai_adapter.py)

- `_pick_api(override)`：`override ∈ {"responses","chat"}` 优先，否则用构造时 `wire_api`。
- **responses 路径** `_responses_stream_responses_async`：
  - 调 `self._async.responses.create(model, input=messages, stream=True, **params)`
  - 监听 SDK 事件：`response.created`→`request_started`、`response.output_item.done`→`tool_call_ready`、`response.output_text.delta`→`assistant_delta`、`response.reasoning_text.delta`→`reasoning_delta`、`response.completed`→`token_usage`+`response_finished(event.response)`。
  - `RESPONSE_FINISHED.data` = OpenAI `Response` pydantic 对象（含 `output`/`usage`/`output_text`）。
- **chat 路径** `_chat_stream_responses_async`：
  - 先 `_to_chat_messages(messages)` 转成 `[{role,content,tool_calls,tool_call_id,...}]`。
  - 调 `chat.completions.create(stream=True)`，聚合 `delta.tool_calls` 与 `delta.content`。
  - `finish_reason` 非空时 `response_finished(payload)`，`payload` 是自聚合 dict（`content`/`tool_calls`/`usage`/`finish_reason`）。
  - `finish_reason=="tool_calls"` 时额外发 `tool_call_ready(list)` 一次性给完整工具列表。

### 5.4 AnthropicAdapter

[anthropic_adapter.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/llm/adapters/anthropic_adapter.py)

- `_to_anthropic_messages`：把 `List[Dict]` 拆成 `(system, messages)`；assistant 的 `tool_calls` 转 `tool_use` 块，tool 角色转 `tool_result` 块。
- `astream_response`：用 `messages.stream(**kwargs)`，逐事件经 `_process_native_event` 映射：
  - `message_start`→`request_started`
  - `content_block_start`(tool_use)→记录 call_id/name
  - `content_block_delta`(text_delta)→`assistant_delta`；(input_json_delta)→`tool_call_delta` 并累积；(thinking_delta)→`reasoning_delta`
  - `content_block_stop`→`tool_call_ready(累积的 tool_call)`
  - `message_delta`→`token_usage`
  - `message_stop`→`response_finished({})`
- 认证：原生 `x-api-key`，第三方（非 claude 开头模型名）用 `Authorization: Bearer`。

### 5.5 数据类

[llm_basics.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/llm/llm_basics.py)

```python
@dataclass ToolCall:        call_id, name, arguments: Dict|str, type
@dataclass LLMMessage:      role, content, tool_calls: List[ToolCall], tool_call_id
@dataclass LLMUsage:        input_tokens, output_tokens, total_tokens
@dataclass LLMResponse:     content, tool_calls, usage, model, finish_reason
@dataclass ToolCallResult:  call_id, result, error, display, metadata, timestamp, summary; .success
```

---

## 6. 工具层

### 6.1 BaseTool 抽象

[base_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/base_tool.py)

```python
class ToolRiskLevel(Enum): SAFE / LOW / MEDIUM / HIGH

class BaseTool(ABC):
    name / display_name / description / parameter_schema / risk_level
    @abstractmethod async def execute(self, **kwargs) -> ToolCallResult
    @abstractmethod def build(self, provider="", func_type="") -> Mapping[str, Any]  # 产出该 provider 的工具声明
    def is_risky(...) / get_risk_level(...) / get_confirmation_details(...)
```

`build(provider)` 由各子类实现，**不同 provider 返回不同格式**（见 §6.4）。

### 6.2 注册机制

[tool_manager.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/tool_manager.py)

- 全局 `TOOL_REGISTRY: Dict[str, ToolEntry]`，`ToolEntry{instance, providers:Set, risk, enabled}`。
- `@register_tool(name=, providers=)`：**类装饰器**，import 时无参实例化并注册（静态工具）。
- `register_instance(name=, instance=, providers=, overwrite=)`：运行时注册（动态工具，如 MCP）。
- `ToolManager.autodiscover(package="pywen.tools")`：`pkgutil` 扫描子模块触发装饰器，跳过 `base_tool/tool_manager/mcp_tool`。
- `list_for_provider(provider, allowlist, safe_mode)`：按 `providers` 白名单（`"*"` 表示全）过滤，支持 allowlist 与 safe_mode（仅 SAFE）。
- `execute(tool_name, tool_args, tool)`：流程 = `PreToolUse hook` → `cli.confirm_tool_call`（权限确认）→ `tool.execute()` → `PostToolUse hook`，返回 `(success, result)`。

### 6.3 工具注册表（provider 映射）

| 工具名 | providers | 文件 |
|---|---|---|
| `shell` | codex | [codex_shell_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/codex_shell_tool.py) |
| `update_plan` | codex | [update_plan_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/update_plan_tool.py) |
| `apply_patch` | **（装饰器已注释，当前未注册）** | [apply_patch_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/apply_patch_tool.py) |
| `bash` | pywen, claude | [bash_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/bash_tool.py) |
| `edit` | claude, pywen | [edit_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/edit_tool.py) |
| `write_file` | claude, pywen | [file_tools.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/file_tools.py) |
| `read_file` | claude, pywen | [file_tools.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/file_tools.py) |
| `glob` | claude, pywen | [glob_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/glob_tool.py) |
| `grep` | claude, pywen | [grep_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/grep_tool.py) |
| `ls` | claude, pywen | [ls_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/ls_tool.py) |
| `web_search` | claude, pywen | [web_search_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/web_search_tool.py) |
| `web_fetch` | claude, pywen | [web_fetch_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/web_fetch_tool.py) |
| `task_tool` | claude | [task_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/task_tool.py) |
| `todo_write` | claude | [todo_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/todo_tool.py) |
| `think_tool` | claude | [think_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/think_tool.py) |
| `memory` | pywen | [memory_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/memory_tool.py) |
| `read_many_files` | pywen | [read_many_files_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/read_many_files_tool.py) |
| `mcp_tool` | 动态注册 | [mcp_tool.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/mcp_tool.py) |

> ⚠️ `apply_patch` 的 `@register_tool` 在 [apply_patch_tool.py:467](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/tools/apply_patch_tool.py#L467) 被注释，当前不会被 `list_for_provider("codex")` 返回。但 `CodexAgent.get_enabled_tools()` 仍列出它（该方法实际未被调用过滤工具，工具来自 `list_for_provider`）。

### 6.4 `build(provider)` 返回格式差异

不同工具的 `build()` 返回**三种格式**，是跨 provider 工具转换的关键陷阱：

1. **扁平格式**（codex 专用：`codex_shell_tool`/`update_plan_tool`）：
   `{type:"function", name, description, strict, parameters}`
2. **嵌套格式**（通用：`edit`/`bash`/`web_fetch`/`mcp`/`ls`/`grep`/`read_many_files`）：
   `{type:"function", function:{name, description, parameters}}`
3. **custom 格式**（`apply_patch` 默认）：
   `{type:"custom", name, description, format}`

> CodexAgent 的 `openai_to_claude_tools` 需兼容三者；当前实现直接访问 `t["name"]`，对嵌套格式会 KeyError（已知问题）。

---

## 7. 配置层

### 7.1 ConfigManager

[manager.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/config/manager.py)

**配置查找优先级**（`_resolve_config_path`）：
1. `--config` 指定路径
2. `find_config_file`：`~/.pywen/pywen_config.yaml` → `./pywen_config.yaml` → 各父目录
3. 找不到则从 `pywen_config.example.yaml` 复制到默认路径并提示

**字段优先级**（`_apply_field_priority`，针对 active agent 的 model 字段）：
`CLI 参数 > YAML 原值 > 环境变量（{AGENT}_{API_KEY|BASE_URL|MODEL} 或裸 {API_KEY|BASE_URL|MODEL}）`

**关键 getter**：
- `get_app_config(args)` → `AppConfig`（合并后）
- `get_active_agent(args)` → `AgentConfig`（含 `.provider`/`.wire_api`/`.model`）
- `get_active_model_name()` / `get_active_model_max_tokens()`
- `get_project_prompt()`：从 cwd 向上收集所有 `PYWEN.md` 拼接
- `get_skills_prompt()`：`SkillsManager.skills_for_cwd()` → `render_skills_section`
- `get_trajectories_dir()`：`~/.pywen/trajectories/`

### 7.2 配置模型

[config.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/config/config.py)（pydantic）

```python
ModelConfig:   model_name, api_key, base_url, temperature, max_tokens, top_p, top_k
AgentConfig:   agent_name, provider: "openai"|"anthropic"|None, wire_api: "chat"|"responses"|None, model: ModelConfig
MCPServerConfig/MCPConfig:   MCP 服务器声明
MemoryMonitorConfig:   check_interval, rules: List[(ratio, interval)], model
AppConfig:   default_agent, agents: List[AgentConfig], permission_level, max_turns=20,
             mcp, memory_monitor, runtime: Dict
```

### 7.3 TokenLimits

[token_limits.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/config/token_limits.py) — `TokenLimits.get_limit(agent_name, model_name)` 返回该模型上下文上限。

### 7.4 配置示例

[pywen_config.example.yaml](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/config/pywen_config.example.yaml)

---

## 8. CLI 与运行时层

[runtime.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/cli/runtime.py)

### 8.1 核心组件

- `PromptDriver`：基于 `prompt_toolkit` 的输入框，绑定快捷键（取消等）。
- `CommandRouter` / `CommandProcessor`：先尝试把输入当斜杠命令处理（`/agent`、`/model`、`/tools`、`/memory`、`/stats`…），`FORWARD` 时才交给 agent。
- `TurnRunner.run_once(user_input, session_id, cancel_token)`：单轮执行 =
  `UserPromptSubmit hook` → `agent_mgr.agent_run()` → `EventPump.run()` → `Stop hook`。
- `EventPump`：消费 `AgentEvent` 流，`cli.handle_events(event)` 渲染；遇到 `TASK_COMPLETE/TURN_MAX_REACHED/WAITING_FOR_USER` 即返回。
- `HeadlessRunner`：`-p` 一次性模式，默认 `set_yolo=True`（跳过权限确认）。
- `InteractiveSession`：REPL 主循环；每轮结束后 `agent_mgr.agent_context_compact(self.mm, turn)` 触发压缩检查。
- `CancellationToken`：`threading.Event` + `current_task.cancel()`，支持 Ctrl+C 中断。

### 8.2 权限模式

`PermissionLevel`：`yolo`（全自动）/ `planning` / `edit-only` / `locked`（默认）。`PermissionManager` 控制 `confirm_tool_call` 是否需要用户确认。

### 8.3 CLI 渲染

[cli_console.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/cli/cli_console.py) — `handle_events` 把 `AgentEvent` 渲染成终端输出（流式文本、工具调用卡片、diff 高亮等）。`diff_display.py` / `highlighted_content.py` 负责差异展示与代码高亮。

---

## 9. 记忆/上下文压缩层

[memory_monitor.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/memory/memory_monitor.py)

`MemoryMonitor.run_monitored(llm_client, cli, history, tokens_used, turn)`：
1. 按 `check_interval` 采样（默认每 5 轮检查，自适应）。
2. `ratio = tokens_used / max_tokens`；`ratio < 0.92` 不压缩。
3. 压缩 = 用 `compression_prompt` 让 LLM 总结历史。
4. `_produce_valid_summary`：多轮质量评估（`_score_summary_quality`，fidelity ≥ 80），不达标依次用 `first_downgrade_prompt` / `second_downgrade_prompt` 降级修补。
5. 兜底 `_fallback_compact_history`：保留最近 30% 且从最近 user 起拼接。

> `BaseAgent.context_compact` 默认实现：压缩成功后把 `conversation_history` 置为 `[LLMMessage(role="user", content=summary)]`。**CodexAgent 重写了它但只更新 `conversation_history`，而其 `run()` 实际读的是 `self.history`，存在不同步问题（见 §11）**。

---

## 10. 横切关注点

### 10.1 Hooks 系统

[hooks/](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/hooks)
- `HookEvent`：`SessionStart` / `UserPromptSubmit` / `PreToolUse` / `PostToolUse` / `Stop` 等。
- `HookManager.emit(event, base_payload, **extra)` → `(ok, msg, extra)`；`ok=False` 可阻断（如 PreToolUse 拦截工具）。
- 配置文件 `~/.pywen/pywen_hooks.yaml`；`matcher.py` 按工具名/正则匹配；`runner.py` 执行外部命令。
- `ToolManager.execute` 内嵌 `PreToolUse`/`PostToolUse` 发射点。

### 10.2 Skills 系统

[skills/](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/skills)
- `SkillsManager.skills_for_cwd()`：扫描 `~/.pywen/skills/` 与项目内 skills，按依赖/排名筛选。
- `render_skills_section` 渲染进 system prompt（由 `get_skills_prompt` 注入）。
- 含 audit / security / health / dependency_resolver / ranker 等子模块。

### 10.3 Trajectory 记录

[utils/trajectory_recorder.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/utils/trajectory_recorder.py)
- `TrajectoryRecorder.start_recording(task, provider, model, max_steps)` + `record_llm_interaction(messages, response, ...)`。
- 落盘到 `~/.pywen/trajectories/`，可用 [docs/trajview/](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/docs/trajview) 可视化。

### 10.4 Session 统计

[utils/session_stats.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/utils/session_stats.py) — `session_stats.set_current_agent` / `record_task_start`，`/stats` 命令读取。

---

## 11. 端到端调用链（交互模式）

```
main.async_main()
  ├─ ConfigManager(args.config).get_app_config(args)
  ├─ PermissionManager / CLIConsole / HookManager / ToolManager.autodiscover()
  ├─ AgentManager(cfg, cli, tool_mgr).init(args.agent)          # 创建具体 Agent
  └─ InteractiveSession.run()
       └─ while True:
            ├─ PromptDriver.read_line()
            ├─ CommandRouter.try_handle(line)  → /command 或 FORWARD
            └─ TurnRunner.run_once(user_input)
                 ├─ HookManager.emit(UserPromptSubmit)           # 可阻断
                 ├─ events = agent_mgr.agent_run(user_input)     # = current.run()
                 │     └─ Agent.run() 产出 AgentEvent 流：
                 │          · 构建 messages（system+env+project+skills+user）
                 │          · while turn < max:
                 │              llm_client.astream_response(messages, **params)
                 │                └─ adapter.astream_response()  → ResponseEvent 流
                 │              Agent 把 ResponseEvent → AgentEvent（含工具执行）
                 │              tool_mgr.execute() → PreToolUse hook → 确认 → execute → PostToolUse
                 ├─ EventPump.run(events)                        # AgentEvent → CLI 渲染
                 └─ HookManager.emit(Stop)
            agent_mgr.agent_context_compact(mm, turn)            # 压缩检查
```

### 11.1 双层事件流（核心机制）

```
Adapter (SDK)          Agent                    EventPump → CLI
─────────────          ─────                    ──────────────
ResponseEvent    →     AgentEvent          →    handle_events
request.started        stream.start
assistant.delta        text.delta
tool_call.ready        tool.call (+ 执行) → tool.result
metrics.token_usage    turn.token_usage
response.finished      turn.complete / task.complete
error                  error
```

Agent 的职责正是**把 `ResponseEvent` 流翻译/增强为 `AgentEvent` 流**，并在 `tool_call.ready` 时插入工具执行。

---

## 12. 关键设计点与已知问题

### 12.1 设计亮点
- **适配器模式解耦 provider**：新增 provider 只需实现 `ProviderAdapter` 协议 + 在 `LLMClient._build_adapter` 注册。
- **工具自注册**：`@register_tool` 让工具即插即用，`providers` 白名单自然分流。
- **双层事件流**：Agent 不直接碰 SDK，CLI 不直接碰 Agent 内部状态，解耦清晰。
- **配置三级合并**：CLI > YAML > ENV，贴合常见 CLI 工具习惯。

### 12.2 已知问题/风险点
1. **CodexAgent `openai_to_claude_tools` 对嵌套格式工具 KeyError**：[codex_agent.py](file:///Users/xiebingfeng/pythonSpaces/Pywen/Pywen/pywen/agents/codex/codex_agent.py) 直接访问 `t["name"]`，对 `edit`/`bash` 等返回嵌套格式的工具会崩溃（见 §6.4）。
2. **CodexAgent `context_compact` 不同步**：压缩只更新 `self.conversation_history`，但 `run()` 读 `self.history`，压缩无效。
3. **CodexAgent `run()` 无 `task_complete` 跳出**：`while` 循环在任务完成后不 break，会继续调 LLM 直到 `turn_cnt_max`。
4. **`apply_patch` 装饰器被注释**：当前不在注册表，`CodexAgent` 无法使用。
5. **`approx_token_count` 是启发式估算**：非精确 tokenize，压缩触发时机可能偏差。
6. **ClaudeAgent 用递归 `_query_recursive`**：深度大时栈风险（受 `max_iterations` 限制）。
7. **同步/非流式 LLM 方法为占位**：`generate_response`/`stream_response` 未实现。

---

## 13. 扩展指南

### 新增 Agent
1. 在 `agents/<name>/` 实现 `XxxAgent(BaseAgent)`，实现 `async run()` 产出 `AgentEvent`。
2. 在 `agent_manager._create_agent` 加分支。
3. 在配置 `agents:` 加 `agent_name` + `provider` + `wire_api` + `model`。

### 新增工具
1. 在 `tools/xxx_tool.py` 写 `class XxxTool(BaseTool)`，实现 `execute()` 与 `build(provider)`。
2. 用 `@register_tool(name="xxx", providers=[...])` 装饰（import 时自动注册）。
3. 动态工具用 `register_instance()`。

### 新增 Provider
1. 在 `llm/adapters/` 实现 `astream_response()` 产出 `ResponseEvent`。
2. 在 `LLMClient._build_adapter` 加 `provider` 分支。
3. 在 `config.AgentConfig.provider` Literal 加新值。

---

*文档生成时间：2026-08-09 | 基于源码静态分析*
