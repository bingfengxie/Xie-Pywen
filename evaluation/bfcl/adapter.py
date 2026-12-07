import asyncio
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

pywen_root = Path(__file__).parent.parent.parent
if str(pywen_root) not in sys.path:
    sys.path.insert(0, str(pywen_root))


class BFCLAdapter:
    """BFCL评测适配器 - 直接调用LLMClient进行单次推理"""

    def __init__(self, llm_client: Any, model: str, name: str = "PyWen-BFCL"):
        self.llm_client = llm_client
        self.model = model
        self.name = name

    def generate(self, prompt: str, functions: List[Dict[str, Any]]) -> str:
        try:
            return asyncio.run(self._async_generate(prompt, functions))
        except Exception as e:
            print(f"生成失败: {e}")
            import traceback
            traceback.print_exc()
            return ""

    async def _async_generate(self, prompt: str, functions: List[Dict[str, Any]]) -> str:
        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": prompt}
        ]
        tools, name_map = self._convert_functions_to_tools(functions)
        params = {"model": self.model, "tools": tools, "max_tokens": 1024}

        content = ""
        tool_calls = []

        stream = self.llm_client.astream_response(messages, **params)
        try:
            async for evt in stream:
                if evt.type == "output_text.delta":
                    content += evt.data
                elif evt.type == "tool_call.ready":
                    if isinstance(evt.data, list):
                        for tc in evt.data:
                            tool_calls.append({
                                "name": tc.get("name", ""),
                                "arguments": tc.get("arguments", {})
                            })
                elif evt.type == "completed":
                    break
                elif evt.type == "error":
                    print(f"LLM错误: {evt.data}")
                    break
        finally:
            await stream.aclose()

        if tool_calls:
            return self._format_tool_calls(tool_calls, name_map)
        if content:
            return self._restore_function_names(self._extract_function_from_response(content), name_map)
        return ""

    def _get_system_prompt(self) -> str:
        return "You are a helpful assistant. When given a function calling task, output the function call directly."

    # BFCL 原始数据使用 Python 类型名，需映射为 JSON Schema 类型
    _TYPE_MAP = {
        "dict": "object",
        "float": "number",
        "double": "number",
        "list": "array",
        "tuple": "array",
        "set": "array",
        "bool": "boolean",
        "str": "string",
        "int": "integer",
        "long": "integer",
    }

    def _convert_functions_to_tools(
        self, functions: List[Dict[str, Any]]
    ) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
        tools = []
        name_map: Dict[str, str] = {}
        for func in functions:
            original_name = func.get("name", "")
            safe_name = self._sanitize_function_name(original_name, name_map)
            tool = {
                "type": "function",
                "function": {
                    "name": safe_name,
                    "description": func.get("description", ""),
                    "parameters": self._normalize_schema(
                        func.get("parameters") or {"type": "object", "properties": {}}
                    )
                }
            }
            tools.append(tool)
        return tools, name_map

    @staticmethod
    def _sanitize_function_name(name: str, name_map: Dict[str, str]) -> str:
        """OpenAI 要求函数名匹配 ^[a-zA-Z0-9_-]+$，BFCL 中存在 math.factorial 这类名字"""
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name or "unknown_function") or "unknown_function"
        if safe in name_map and name_map[safe] != name:
            idx = 2
            while f"{safe}_{idx}" in name_map:
                idx += 1
            safe = f"{safe}_{idx}"
        name_map[safe] = name
        return safe

    def _normalize_schema(self, schema: Any) -> Any:
        if isinstance(schema, list):
            return [self._normalize_schema(s) for s in schema]
        if not isinstance(schema, dict):
            return schema

        # 无类型约束的 "any" 直接去掉 type 键，避免部分网关校验失败
        raw_type = schema.get("type")
        if isinstance(raw_type, list):
            normalized = [self._TYPE_MAP.get(str(t).lower(), str(t).lower()) for t in raw_type if str(t).lower() != "any"]
            schema = dict(schema)
            if normalized:
                schema["type"] = normalized[0] if len(normalized) == 1 else normalized
            else:
                schema.pop("type", None)
        elif isinstance(raw_type, str):
            lowered = raw_type.lower()
            if lowered == "any":
                schema = {k: v for k, v in schema.items() if k != "type"}
            else:
                mapped = self._TYPE_MAP.get(lowered, lowered)
                if mapped != raw_type:
                    schema = dict(schema)
                    schema["type"] = mapped

        result = {}
        for key, value in schema.items():
            if key in ("properties",) and isinstance(value, dict):
                result[key] = {k: self._normalize_schema(v) for k, v in value.items()}
            elif key in ("items", "additionalProperties", "anyOf", "oneOf", "allOf", "not"):
                result[key] = self._normalize_schema(value)
            else:
                result[key] = value
        return result

    def _restore_function_names(self, text: str, name_map: Dict[str, str]) -> str:
        for safe, original in name_map.items():
            if safe != original and safe in text:
                text = re.sub(rf"\b{re.escape(safe)}\b", original, text)
        return text

    def _format_tool_calls(self, tool_calls: List[Dict[str, Any]], name_map: Optional[Dict[str, str]] = None) -> str:
        name_map = name_map or {}
        results = []
        for tc in tool_calls:
            name = name_map.get(tc.get("name", ""), tc.get("name", ""))
            args = tc.get("arguments", {})
            if isinstance(args, dict):
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
            else:
                args_str = str(args)
            results.append(f"{name}({args_str})")
        return "\n".join(results)

    def _extract_function_from_response(self, response: str) -> str:
        response = response.strip()
        code_match = re.search(r'```(?:python)?\s*(.*?)\s*```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
            if re.match(r'^\w+\(.*\)$', code, re.DOTALL):
                return code
        func_match = re.search(r'(\w+)\s*\((.*?)\)', response, re.DOTALL)
        if func_match:
            return func_match.group(0)
        return response


def create_bfcl_adapter(llm_client: Any, model: str, name: Optional[str] = None) -> BFCLAdapter:
    adapter_name = name or "PyWen-BFCL"
    return BFCLAdapter(llm_client=llm_client, model=model, name=adapter_name)

