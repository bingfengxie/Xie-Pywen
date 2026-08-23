"""Pywen Agent implementation with streaming logic."""
import json
import os
import platform
import shutil
import subprocess
import traceback
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Mapping

from pywen.agents.agent_events import AgentEvent
from pywen.agents.base_agent import BaseAgent
from pywen.config.token_limits import TokenLimits
from pywen.llm.llm_basics import LLMMessage, LLMResponse, ToolCall
from pywen.llm.llm_events import LLM_Events
from pywen.utils.session_stats import session_stats

from .prompts import (
    BASE_PROMPT_DEFAULT,
    GIT_INFO_BLOCK,
    RUNTIME_ENV_LINUX_PROMPT,
    RUNTIME_ENV_MACOS_PROMPT,
    RUNTIME_ENV_WINDOWS_PROMPT,
    SANBOX_DEFAULT,
    SANBOX_OUTSIDE,
    SANDBOX_MACOS_SEATBELT_PROMPT,
)


class PywenAgent(BaseAgent):
    """Pywen Agent with streaming iterative tool calling logic."""
    
    def __init__(self, config_mgr, cli, tool_mgr):
        super().__init__(config_mgr, cli, tool_mgr)
        self.type = "PywenAgent"
        session_stats.set_current_agent(self.type)
        self.current_turn_index = 0
        self.max_turns = self.config_mgr.get_app_config().max_turns
        self.system_prompt = self.get_core_system_prompt()
        self.conversation_history = self._update_system_prompt(self.system_prompt)
        self.file_metrics = {} 
    
    async def run(self, user_message: str) -> AsyncGenerator[AgentEvent, None]:
        """Run agent with streaming output and task continuation."""
        model_name = self.config_mgr.get_active_model_name() or ""
        # ✅ 使用 Agent 实际配置的 provider 查表（之前写死 "qwen" 会导致 glm 模型
        # 落到 MODEL_LIMITS["qwen"] 的默认值 40K，从而让 memory_monitor/cli 认为
        # 40K+ tokens 就算超限，但 glm-4.5-air 实际能支持 131K，结果产生「模型
        # 端报 Prompt exceeds max length 但 Agent 端完全没压缩」的错配）
        provider_name = self.config_mgr.get_active_agent().provider or "pywen"
        max_tokens = TokenLimits.get_limit(provider_name, model_name)
        # 再兜底：如果查表结果 < 50K（典型回落到默认 40K），且当前模型属于 glm 系列
        # （glm-4.5-air=131K / glm-4.6≈200K / glm-4.7=200K），按 glm 主流 200K 兜底，
        # 避免因 provider 写错或 token_limits 漏配导致压缩逻辑误判
        if max_tokens < 50000 and "glm" in (model_name or "").lower():
            max_tokens = 200000 - 20000
        self.cli.set_max_context_tokens(max_tokens)
        # 把本次运行确定的 max_tokens 存下来，供每轮 _process_turn_stream 截断使用
        self._current_agent_max_tokens = max_tokens
        self._current_agent_model = model_name
        self._current_agent_provider = provider_name
        await self.setup_tools_mcp()
        self.current_turn_index = 0
        session_stats.record_task_start(self.type)
        self.trajectory_recorder.start_recording(
            task=user_message,
            provider=self.config_mgr.get_active_agent().provider or "",
            model= model_name,
            max_steps=self.max_turns
        )
        yield AgentEvent.user_message(user_message, self.current_turn_index)

        cwd_prompt = (
            f"Please note that the user launched Pywen under the path {Path.cwd()}.\n"
            "All subsequent file-creation, file-writing, file-reading, and similar "
            "operations should be performed within this directory."
        )
        env_prompt = self._build_env_prompt()
        project_prompt = self.config_mgr.get_project_prompt()

        # 将项目提示、环境信息、技能提示合并，再与初始化时写入的 core system prompt 合并为
        # 一条 SYSTEM 消息，避免多条 system/user 连续消息破坏 Chat Completions API 约定
        system_parts = []
        # 1) 初始化阶段写入的 core system prompt
        if self.conversation_history and self.conversation_history[0].role == "system":
            core = self.conversation_history[0].content or ""
            if core:
                system_parts.append(core)
            # 先清理掉旧的单条 system，后续统一写入
            self.conversation_history = self.conversation_history[1:]
        # 2) 运行时动态信息
        if project_prompt:
            system_parts.append(project_prompt)
        system_parts.append(env_prompt + "\n" + cwd_prompt)
        if self.skills_prompt:
            system_parts.append(self.skills_prompt)
        combined_system = "\n\n---\n\n".join(p for p in system_parts if p)
        if combined_system:
            self.conversation_history.insert(
                0, LLMMessage(role="system", content=combined_system)
            )
        # 用户实际的输入：单独一条 user 消息
        self.conversation_history.append(LLMMessage(role="user", content=user_message))

        while self.current_turn_index < self.max_turns:
            async for event in self._process_turn_stream():
                yield event

    async def _process_turn_stream(self) -> AsyncGenerator[AgentEvent, None]:
        messages = [self._convert_single_message(msg) for msg in self.conversation_history]
        trajectory_msg = self.conversation_history.copy()
        tools = [tool.build("pywen") for tool in self.tool_mgr.list_for_provider("pywen")]
        completed_resp : LLMResponse = LLMResponse(content = "")
        assistant_text_buffer: str = ""
        tool_calls_pending: list | None = None

        tokens_used = sum(self.approx_token_count(m.content or "") for m in self.conversation_history)
        # 加上 tools schema 的粗估（每个工具描述 + 参数，约 500 tokens/工具）
        tools_tokens_est = len(tools) * 500
        tokens_used_total = tokens_used + tools_tokens_est
        self.cli.set_current_tokens(tokens_used_total)

        # ============================================================
        # 🚀 发送前预截断：如果估算 tokens 超过 limit，就强制裁剪历史消息
        # 避免出现模型端报 400 / code=1261 "Prompt exceeds max length"
        # 但 Agent 侧完全不知道的情况（之前 memory_monitor 只在 92% 触发，
        # 对于 glm-4.5-air 实际 131K 而 Agent 以为只有 40K 的场景，根本
        # 不会触发压缩，结果必然爆）
        # ============================================================
        limit = getattr(self, "_current_agent_max_tokens", None) or 40000
        if tokens_used_total > limit:
            self.cli.print(
                f"⚠️  Tokens overflow: est. {tokens_used_total} > limit {limit}. "
                "Trimming history before LLM call (retain system + last msgs).",
                "yellow",
            )
            # 保留 system（第一条如果是 system）+ 最新的若干条消息；
            # 同时保证 tool/assistant 成对（如果有 tool_calls）
            kept = list(self.conversation_history)
            # 保留 system
            prefix_system = []
            if kept and kept[0].role == "system":
                prefix_system = [kept[0]]
                kept = kept[1:]

            # 目标：前缀保留后，剩余占用 tokens 不超过 70% limit
            headroom = int(limit * 0.7) - sum(
                self.approx_token_count(m.content or "") for m in prefix_system
            ) - tools_tokens_est
            headroom = max(headroom, int(limit * 0.3))
            # 从尾部往前裁剪
            new_tail_rev = []
            consumed = 0
            for m in reversed(kept):
                mt = self.approx_token_count(m.content or "")
                if consumed + mt > headroom:
                    break
                new_tail_rev.append(m)
                consumed += mt
            new_history = prefix_system + list(reversed(new_tail_rev))
            # 至少保留 1 条 system + 最后一条 user（如果有的话），避免空历史
            if not any(m.role == "user" for m in new_history):
                users = [m for m in self.conversation_history if m.role == "user"]
                if users:
                    new_history.append(users[-1])
            if not any(m.role == "system" for m in new_history) and prefix_system:
                new_history.insert(0, prefix_system[0])
            self.conversation_history = new_history
            # 重建 messages，使用裁剪后的历史
            messages = [self._convert_single_message(msg) for msg in self.conversation_history]
            trajectory_msg = self.conversation_history.copy()
            tokens_used_total = sum(
                self.approx_token_count(m.content or "") for m in self.conversation_history
            ) + tools_tokens_est
            self.cli.set_current_tokens(tokens_used_total)

        async for event in self.llm_client.astream_response(messages= messages, tools= tools, api = "chat"):
            if event.type == LLM_Events.REQUEST_STARTED:
                yield AgentEvent.llm_stream_start()
            elif event.type == LLM_Events.ASSISTANT_DELTA:
                assistant_text_buffer += str(event.data)
                yield AgentEvent.text_delta(str(event.data))
            elif event.type == LLM_Events.TOOL_CALL_DELTA:
                tc_data = event.data
                if tc_data is None:
                    continue
            elif event.type == LLM_Events.TOOL_CALL_READY:
                # 返回内容是tool_calls 字典列表
                # 先缓存，等 RESPONSE_FINISHED 时与文本内容一起写入 assistant 消息
                tool_calls = event.data or {}
                tool_calls_pending = [ToolCall.from_raw(tc) for tc in tool_calls]
            elif event.type == LLM_Events.TOKEN_USAGE:
                # 更新 token 使用统计
                usage = event.data or {}
                total = usage.get("total_tokens", 0)
                yield AgentEvent.turn_token_usage(total)
            elif event.type == LLM_Events.ERROR:
                # 将 LLM 层的错误向上传递，包含 traceback 信息
                yield AgentEvent.error(str(event.data or "Unknown LLM error"),
                                       traceback=(event.data.get("traceback") if isinstance(event.data, dict) else None))
            elif event.type == LLM_Events.RESPONSE_FINISHED:
                self.current_turn_index += 1
                if not event.data:
                    continue
               # 处理结束状态
                finish_reason = event.data.get("finish_reason")
                completed_resp = LLMResponse.from_raw(event.data or {})
                # 如果流式文本 buffer 为空，则使用 response_finished 中汇总的 content 作为兜底
                text_content = assistant_text_buffer or (completed_resp.content if completed_resp else "")

                # 1) 有 tool_calls：保存 assistant 消息（含文本）→ 执行工具 → 追加 tool 结果
                if tool_calls_pending:
                    tc_list = tool_calls_pending
                    # 当有 tool_calls 时，content 不应为空字符串：若无文字则置 None（API 语义）
                    assistant_msg = LLMMessage(
                        role="assistant",
                        tool_calls = tc_list,
                        content = text_content if text_content else None,
                    )
                    self.conversation_history.append(assistant_msg)
                    self.trajectory_recorder.record_llm_interaction(
                        messages= trajectory_msg,
                        response= completed_resp, 
                        provider=self.config_mgr.get_active_agent().provider or "",
                        model=self.config_mgr.get_active_model_name() or "",
                        tools=tools,
                        agent_name=self.type,
                    )
                    # 执行工具调用，拿到结果，填充tool LLMMessage
                    async for tc_event in self._process_tool_calls(tc_list):
                        yield tc_event
                    # 本轮结束（不触发 task_complete），while 循环进入下 turn
                    return

                # 2) 无 tool_calls：仅保存 assistant 文本消息
                if text_content is not None and str(text_content).strip() != "":
                    self.conversation_history.append(
                        LLMMessage(role="assistant", content=text_content)
                    )

                self.trajectory_recorder.record_llm_interaction(
                    messages= trajectory_msg,
                    response= completed_resp, 
                    provider=self.config_mgr.get_active_agent().provider or "",
                    model=self.config_mgr.get_active_model_name() or "",
                    tools=tools,
                    agent_name=self.type,
                )

                if finish_reason and finish_reason != "tool_calls":
                    yield AgentEvent.task_complete(finish_reason)

    def _convert_single_message(self, msg: LLMMessage) -> Dict[str, Any]:
        role = msg.role
        data: Dict[str, Any] = {"role": role}
        if role in ("system", "user"):
            data["content"] = msg.content or ""
            return data
    
        if role == "assistant":
            has_tool_calls = bool(msg.tool_calls)
            if msg.content is not None and str(msg.content) != "":
                data["content"] = msg.content
            elif not has_tool_calls:
                # 纯文本 assistant 必须带 content，即使为空串（不发送 content=null）
                data["content"] = msg.content or ""
            if has_tool_calls:
                converted_tool_calls = []
                for tc in msg.tool_calls:
                    converted_tool_calls.append({
                        "id": tc.call_id,
                        "type": tc.type or "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments or {}),
                        },
                    })
                data["tool_calls"] = converted_tool_calls
            return data

        if role == "tool":
            if not msg.tool_call_id:
                raise ValueError("Tool message must have tool_call_id")
            data["tool_call_id"] = msg.tool_call_id
            # tool 消息 content 必须为字符串，不能为 None
            data["content"] = str(msg.content) if msg.content is not None else ""
            return data
    
        raise ValueError(f"Unsupported role for OpenAI messages: {role!r}")
 
    async def _process_tool_calls(self, tool_calls : List[ToolCall]) -> AsyncGenerator[AgentEvent, None]:
        # 2. 执行工具调用，拿到结果，填充tool LLMMessage
        for tc in tool_calls:
            tool = self.tool_mgr.get_tool(tc.name)
            if not tool:
                continue
            name = tc.name
            call_id = tc.call_id
            arguments = {}
            if isinstance(tc.arguments, Mapping):
                arguments = dict(tc.arguments)
            elif isinstance(tc.arguments, str) and tc.name == "apply_patch":
                arguments = {"input": tc.arguments}
           
            yield AgentEvent.tool_call(call_id, name, arguments)
            try:
                is_success, result = await self.tool_mgr.execute(name, arguments, tool)
                if not is_success:
                    msg = LLMMessage(role="tool", content= str(result), tool_call_id= call_id)
                    self.conversation_history.append(msg)
                    yield AgentEvent.tool_result(call_id, name, result, False, arguments)
                    continue
                yield AgentEvent.tool_result(call_id, name, result, True, arguments)
                content = result if isinstance(result, str) else json.dumps(result)
                tool_msg = LLMMessage(role="tool", content= content, tool_call_id=tc.call_id)
                self.conversation_history.append(tool_msg)
            except Exception as e:
                error_msg = f"Tool execution failed: {str(e)}"
                tool_msg = LLMMessage(role="tool", content= error_msg, tool_call_id=tc.call_id)
                self.conversation_history.append(tool_msg)
                yield AgentEvent.tool_result(call_id, name, error_msg, False, arguments)

    def _build_env_prompt(self) -> str:
        sys_name = platform.system()
        release = platform.release()
        python = platform.python_version()
    
        if sys_name == "Windows":
            comspec = os.environ.get("COMSPEC", "")
            ps = shutil.which("powershell") or shutil.which("pwsh")
            shell_hint = "PowerShell preferred" if ps else "cmd.exe"
    
            return RUNTIME_ENV_WINDOWS_PROMPT.format(
                release=release,
                python=python,
                shell_hint=shell_hint,
                comspec=comspec,
            )
    
        if sys_name == "Darwin":
            return RUNTIME_ENV_MACOS_PROMPT.format(
                release=release,
                python=python,
            )
    
        # Linux / other Unix
        return RUNTIME_ENV_LINUX_PROMPT.format(
            release=release,
            python=python,
        )

    def _update_system_prompt(self, system_prompt: str) -> List[LLMMessage]:
        prompt = system_prompt.rstrip()
        system_message = LLMMessage(role="system", content= prompt)
        return [system_message]

    def get_core_system_prompt(self,user_memory: str = "") -> str:
        PYWEN_CONFIG_DIR = Path.home() / ".pywen"
        system_md_enabled = False
        system_md_path = (PYWEN_CONFIG_DIR / "system.md").resolve()
        system_md_var = os.environ.get("PYWEN_SYSTEM_MD", "").lower()
        if system_md_var and system_md_var not in ["0", "false"]:
            system_md_enabled = True
            if system_md_var not in ["1", "true"]:
                system_md_path = Path(system_md_var).resolve()
            if not system_md_path.exists():
                raise FileNotFoundError(f"Missing system prompt file '{system_md_path}'")

        def is_git_repository(path: Path) -> bool:
            """Check if the given path is inside a Git repository."""
            try:
                subprocess.run(
                    ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                return True
            except subprocess.CalledProcessError:
                return False

        def sandbox_info() -> str:
            if os.environ.get("SANDBOX") == "sandbox-exec":
                return SANDBOX_MACOS_SEATBELT_PROMPT 
            elif os.environ.get("SANDBOX"):
                return SANBOX_DEFAULT 
            else:
                return SANBOX_OUTSIDE 

        def git_info_block() -> str:
            if not is_git_repository(Path.cwd()):
                return "" 
            return  GIT_INFO_BLOCK

        base_prompt = system_md_path.read_text() if system_md_enabled else BASE_PROMPT_DEFAULT.strip()

        write_system_md_var = os.environ.get("PYWEN_WRITE_SYSTEM_MD", "").lower()
        if write_system_md_var and write_system_md_var not in ["0", "false"]:
            target_path = (
                system_md_path
                if write_system_md_var in ["1", "true"]
                else Path(write_system_md_var).resolve()
            )
            target_path.write_text(base_prompt)

        base_prompt += "\n" + sandbox_info()
        base_prompt += "\n" + git_info_block()

        if user_memory.strip():
            base_prompt += f"\n\n---\n\n{user_memory.strip()}"

        return base_prompt
