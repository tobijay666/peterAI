"""LLM Router managing multi-provider fail-soft execution policies."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import yaml
from core.interfaces import Message
from core.logger import logger
from llm.providers.base import BaseProvider, ProviderError, _supports_kwarg

# Background calls (topic spotting, sufficiency judge, curiosity, claim extraction, subjects…)
# pass no policy. They need a short JSON answer in seconds, so they go to fast hosted models
# first and to the local model last, always with thinking switched off.
DEFAULT_UTILITY_POLICY = ["groq", "nvidia", "ollama", "openrouter", "huggingface"]
from llm.providers.groq import GroqProvider
from llm.providers.huggingface import HuggingFaceProvider
from llm.providers.nvidia import NvidiaProvider
from llm.providers.ollama import OllamaProvider
from llm.providers.openrouter import OpenRouterProvider

PROVIDER_CLASSES = {
    "ollama": OllamaProvider,
    "nvidia": NvidiaProvider,
    "groq": GroqProvider,
    "openrouter": OpenRouterProvider,
    "huggingface": HuggingFaceProvider,
}


class LLMRouter:
    """Orchestrates provider execution policies, fallback sequences, and token accounting."""

    def __init__(
        self,
        config_path: str = "config/providers.yaml",
        providers: Optional[Dict[str, BaseProvider]] = None,
    ):
        self.config_path = Path(config_path)
        self.providers: Dict[str, BaseProvider] = {}
        self.token_stats: Dict[str, int] = {}
        self.utility_policy: Optional[List[str]] = None
        if providers is not None:
            # Test/injection path: skip config loading entirely
            self.providers = providers
            self.token_stats = {k: 0 for k in providers}
        else:
            self.load_config()

    def load_config(self) -> None:
        if not self.config_path.exists():
            logger.warning(f"Router config {self.config_path} missing. Initializing default providers.")
            self._init_defaults()
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                prov_data = data.get("providers", {})
                routing = data.get("routing") or {}
                if isinstance(routing.get("utility_policy"), list):
                    self.utility_policy = [str(p).lower() for p in routing["utility_policy"]]
                for key, p_info in prov_data.items():
                    cls = PROVIDER_CLASSES.get(key.lower(), BaseProvider)
                    provider = cls(
                        name=p_info.get("name", key),
                        base_url=p_info.get("base_url", ""),
                        api_key_env=p_info.get("api_key_env", ""),
                        models=p_info.get("models", []),
                        priority=p_info.get("priority", 50),
                        timeout=p_info.get("timeout"),
                    )
                    self.providers[key.lower()] = provider
                    self.token_stats[key.lower()] = 0
            logger.info(f"LLMRouter initialized with {len(self.providers)} providers.")
        except Exception as e:
            logger.error(f"Failed to load LLM Router config: {e}. Falling back to defaults.")
            self._init_defaults()

    def _init_defaults(self) -> None:
        self.providers = {
            "ollama": OllamaProvider(),
            "nvidia": NvidiaProvider(),
            "groq": GroqProvider(),
            "openrouter": OpenRouterProvider(),
            "huggingface": HuggingFaceProvider(),
        }
        for k in self.providers:
            self.token_stats[k] = 0

    def _utility_ladder(self) -> List[str]:
        """Provider order for background calls: the configured utility_policy (or the default),
        then any other configured provider by priority."""
        base = self.utility_policy or DEFAULT_UTILITY_POLICY
        rest = sorted((k for k in self.providers if k not in base), key=lambda k: self.providers[k].priority)
        return [k for k in base if k in self.providers] + rest

    @staticmethod
    def _call(fn: Any, think: Optional[bool], **kwargs: Any) -> Dict[str, Any]:
        if think is not None and _supports_kwarg(fn, "think"):
            kwargs["think"] = think
        return fn(**kwargs)

    def complete(
        self,
        messages: List[Message],
        policy: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        think: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Executes LLM completion using policy fallback ladder.

        No policy = a background call: the utility ladder, thinking off (unless think=True).
        With a policy (an agent's own ladder) the model's default thinking is kept."""
        if not policy:
            policy = self._utility_ladder()
            if think is None:
                think = False

        errors = []
        for prov_key in policy:
            prov_key_clean = prov_key.lower()
            provider = self.providers.get(prov_key_clean)

            if not provider or not provider.is_available():
                logger.debug(f"Skipping provider {prov_key} (not available or missing API key).")
                continue

            try:
                res = self._call(provider.complete, think, messages=messages, tools=tools,
                                 temperature=temperature, max_tokens=max_tokens)
                # Track usage
                usage = res.get("usage", {})
                total_tokens = usage.get("total_tokens", 0)
                self.token_stats[prov_key_clean] += total_tokens

                return res
            except Exception as e:
                msg = f"Provider {prov_key} failed: {e}"
                logger.warning(msg)
                errors.append(msg)
                continue

        raise ProviderError(f"All providers in policy {policy} failed. Details: {errors}")

    def stream(
        self,
        messages: List[Message],
        on_delta: Callable[[str], None],
        policy: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        think: Optional[bool] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Streaming twin of complete(): same fallback ladder, but a provider is only
        abandoned for the next one if it failed before emitting any content.
        ``on_reasoning`` receives the model's thinking as it streams (never stored)."""
        if not policy:
            policy = self._utility_ladder()
            if think is None:
                think = False
        errors = []
        for prov_key in policy:
            key = prov_key.lower()
            provider = self.providers.get(key)
            if not provider or not provider.is_available():
                continue
            emitted = {"any": False}

            def _relay(d: str) -> None:
                emitted["any"] = True
                on_delta(d)

            try:
                if hasattr(provider, "stream"):
                    kw: Dict[str, Any] = dict(messages=messages, on_delta=_relay, tools=tools,
                                              temperature=temperature, max_tokens=max_tokens)
                    if on_reasoning is not None and _supports_kwarg(provider.stream, "on_reasoning"):
                        kw["on_reasoning"] = on_reasoning
                    return self._call(provider.stream, think, **kw)
                res = self._call(provider.complete, think, messages=messages, tools=tools,
                                 temperature=temperature, max_tokens=max_tokens)
                if res.get("content") and not res.get("tool_calls"):
                    _relay(res["content"])
                return res
            except Exception as e:
                if emitted["any"] or type(e).__name__ == "StreamCancelled":
                    raise
                errors.append(f"Provider {prov_key} failed: {e}")
                logger.warning(errors[-1])
        raise ProviderError(f"All providers in policy {policy} failed. Details: {errors}")

    def get_token_usage(self) -> Dict[str, int]:
        return self.token_stats.copy()
