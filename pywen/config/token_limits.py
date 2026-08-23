class TokenLimits:
    """Token limit management for different models."""
    MODEL_LIMITS = {
        "qwen": {
            "qwen3-coder-plus": 1000000,
            "Qwen/Qwen3-Coder-480B-A35B-Instruct": 1000000,
            "Qwen/Qwen3-Coder-30B-A3B-Instruct": 20000,
            "kimi-k2.7-code": 200000,
        },
        "openai": {
            "gpt-4": 8192,
            "gpt-3.5-turbo": 4096,
            "gpt-4.1": 1047576 - 20000,
            "gpt-5": 400000 - 20000,
            "gpt-nano": 400000 - 20000,
            "gpt-5-mini": 400000 - 20000,
            "gpt-5-codex": 400000 - 20000,
            "kimi-k2.7-code": 200000,
            # Zhipu (Z.ai) GLM-4.5 Air: 公开 context window = 131,072 tokens
            # 见 Z.ai 官方文档 / cloudprice.net / tokenrate.dev 等第三方数据
            # 留 20,000 tokens buffer，同时兼容大小写两种写法（glm-4.5-air / GLM-4.5-Air）
            "glm-4.5-air": 131072 - 20000,
            "GLM-4.5-Air": 131072 - 20000,
            "glm-4.5": 131072 - 20000,
            "GLM-4.5": 131072 - 20000,
            # GLM-4.6: context window = 202,752 tokens
            "glm-4.6": 202752 - 20000,
            "GLM-4.6": 202752 - 20000,
            # GLM-4.7: 官方 context window = 200K tokens（智谱/Z.ai 官方文档）
            # 留 20,000 tokens buffer，兼容大小写两种写法
            "glm-4.7": 200000 - 20000,
            "GLM-4.7": 200000 - 20000,
        },
        "anthropic": {
            "claude-2": 100000,
            "claude-instant-100k": 100000,
            "claude-4": 1000000 - 20000,
            "claude-4-100k": 100000 - 20000,
            "claude-4.5": 1000000 - 20000,
            "GLM-4.5": 131072 - 20000,
            "GLM-4.6": 202752 - 20000,
            # Claude provider 下也可能用到 glm-4.5-air，保持大小写一致
            "glm-4.5-air": 131072 - 20000,
            "GLM-4.5-Air": 131072 - 20000,
            "glm-4.7": 200000 - 20000,
            "GLM-4.7": 200000 - 20000,
        },
        # Z.ai / 智谱作为独立 provider 时的 context 限制（保持大小写两个条目）
        "z": {
            "glm-4.5-air": 131072 - 20000,
            "GLM-4.5-Air": 131072 - 20000,
            "glm-4.5": 131072 - 20000,
            "GLM-4.5": 131072 - 20000,
            "glm-4.6": 202752 - 20000,
            "GLM-4.6": 202752 - 20000,
            "glm-4.7": 200000 - 20000,
            "GLM-4.7": 200000 - 20000,
        },
        "zhipu": {
            "glm-4.5-air": 131072 - 20000,
            "GLM-4.5-Air": 131072 - 20000,
            "glm-4.5": 131072 - 20000,
            "GLM-4.5": 131072 - 20000,
            "glm-4.6": 202752 - 20000,
            "GLM-4.6": 202752 - 20000,
            "glm-4.7": 200000 - 20000,
            "GLM-4.7": 200000 - 20000,
        },
    }
    
    @classmethod
    def get_limit(cls, provider: str, model: str) -> int:
        """Get token limit for a specific model.

        查找逻辑（避免大小写、拼写差异导致回落到默认 40K）：
        1) 先用传入的 provider/model 精确查找
        2) 按 provider 不区分大小写、model 不区分大小写二次匹配
        3) 仍找不到再回落到默认 40,000 tokens
        """
        def _find(prov: str, mdl: str):
            # 1) 精确匹配
            if prov in cls.MODEL_LIMITS and mdl in cls.MODEL_LIMITS[prov]:
                return cls.MODEL_LIMITS[prov][mdl]
            # 2) 大小写不敏感匹配
            prov_map = {k.lower(): v for k, v in cls.MODEL_LIMITS.items()}
            if prov.lower() not in prov_map:
                return None
            model_map = prov_map[prov.lower()]
            # 先试 model 精确，再试 case-insensitive
            if mdl in model_map:
                return model_map[mdl]
            mdll = mdl.lower()
            for k, v in model_map.items():
                if k.lower() == mdll:
                    return v
            return None

        limit = _find(provider or "", model or "")
        if limit is not None:
            return limit
        return 40000
    
    @classmethod
    def estimate_tokens(cls, text: str) -> int:
        """Rough estimation of token count."""
        # Simple approximation: ~4 characters per token
        return len(text) // 4
    
    @classmethod
    def should_compress(cls, current_tokens: int, limit: int, threshold: float = 0.8) -> bool:
        """Check if conversation should be compressed."""
        return current_tokens > (limit * threshold)
