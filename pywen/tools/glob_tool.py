import glob
from typing import Any, Mapping

from pywen.tools.tool_manager import register_tool

from .base_tool import BaseTool, ToolCallResult

CLAUDE_DESCRIPTION = """
- Fast file pattern matching tool that works with any codebase size
- Supports glob patterns like "**/*.js" or "src/**/*.ts"
- Returns matching file paths sorted by modification time
- Use this tool when you need to find files by name patterns
- When you are doing an open ended search that may require multiple rounds of globbing and grepping, use the Agent tool instead
- You have the capability to call multiple tools in a single response. It is always better to speculatively perform multiple searches as a batch that are potentially useful.
"""

@register_tool(name="glob", providers=["claude", "pywen",])
class GlobTool(BaseTool):
    name="glob"
    display_name="Find Files"
    description="Find files using glob patterns"
    parameter_schema={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match files (e.g., '*.py', '**/*.txt')"
            },
            "recursive": {
                "type": "boolean",
                "description": "Enable recursive search (default: true)",
                "default": True
            }
        },
        "required": ["pattern"]
    }
    
    async def execute(self, **kwargs) -> ToolCallResult:
        """Find files using glob pattern."""
        pattern = kwargs.get("pattern")
        recursive = kwargs.get("recursive", True)
        
        if not pattern:
            return ToolCallResult(call_id="", error="No pattern provided")
        
        try:
            matches = glob.glob(pattern, recursive=True) if recursive else glob.glob(pattern)
            
            if not matches:
                return ToolCallResult(call_id="", result="No files found matching pattern")
            
            matches.sort()
            
            return ToolCallResult(call_id="", result="\n".join(matches))
        
        except Exception as e:
            return ToolCallResult(call_id="", error=f"Error finding files: {str(e)}")

    def build(self, provider:str = "", func_type: str = "") -> Mapping[str, Any]:
        if provider.lower() == "claude" or provider.lower() == "anthropic":
            res = {
                "name": self.name,
                "description": CLAUDE_DESCRIPTION,
                "input_schema": self.parameter_schema,
            }
        else:
            res = {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": self.parameter_schema
                }
            }
        return res


@register_tool(name="find", providers=["claude", "pywen"])
class FindTool(GlobTool):
    """
    GlobTool 的别名工具。

    一些模型（特别是微调后的 SWE-bench 风格模型）会优先使用名为 `find` 的工具来做
    文件查找；如果注册表中不存在这个名字，会直接抛出 KeyError 并把整条对话打断，
    导致 SWE-bench 评估实例以「No patch」告终。

    通过注册一个 `find` 别名直接复用 GlobTool 的执行与 build 逻辑，可以
    让两种工具名都被正确解析、执行，避免无意义的失败。
    """

    name = "find"
    display_name = "Find Files (find alias)"
    description = (
        "Find files using glob patterns (alias of glob). "
        "Accepts pattern (e.g. '**/*.py') and optional recursive (default True). "
        "Returns matching file paths, one per line."
    )
