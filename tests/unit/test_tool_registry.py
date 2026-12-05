"""Unit tests for ToolRegistry schema generation, guardrail enforcement, and dispatch."""

from core.interfaces import ToolResult
from tools.registry import ToolRegistry
from tts.service import TTSService


def test_registry_register_and_get_schemas(guardrails):
    reg = ToolRegistry(guardrails=guardrails)
    schema_a = {"name": "alpha", "description": "Alpha tool", "parameters": {"type": "object"}}
    schema_b = {"name": "beta", "description": "Beta tool", "parameters": {"type": "object"}}

    reg.register("alpha", lambda x="1": ToolResult(success=True, output=x), schema_a)
    reg.register("beta", lambda: ToolResult(success=True, output="b"), schema_b)

    schemas = reg.get_schemas(["alpha", "nonexistent"])
    assert schemas == [{"type": "function", "function": schema_a}]


def test_registry_dispatch_success_unknown_and_exception(guardrails):
    reg = ToolRegistry(guardrails=guardrails)
    reg.register(
        "echo",
        lambda msg: ToolResult(success=True, output=f"echo:{msg}"),
        {"name": "echo", "description": "Echo", "parameters": {"type": "object"}},
    )
    reg.register(
        "boom",
        lambda: (_ for _ in ()).throw(RuntimeError("crash")),
        {"name": "boom", "description": "Boom", "parameters": {"type": "object"}},
    )

    ok = reg.dispatch("echo", {"msg": "hello"}, caller_agent="peter")
    assert ok.success is True
    assert ok.output == "echo:hello"

    missing = reg.dispatch("unknown_tool", {})
    assert missing.success is False
    assert "not registered" in missing.error

    crashed = reg.dispatch("boom", {})
    assert crashed.success is False
    assert "unhandled exception" in crashed.error


def test_registry_blocks_guardrail_violations():
    from core.guardrails import GuardrailManager

    called = []
    reg = ToolRegistry(guardrails=GuardrailManager("config/guardrails.json"))
    reg.register(
        "read_file",
        lambda file_path: (called.append(file_path), ToolResult(success=True, output="ok"))[1],
        {"name": "read_file", "description": "Read", "parameters": {"type": "object"}},
    )

    res_secret = reg.dispatch("read_file", {"file_path": "d:/peterAI/.env"}, caller_agent="filesystem")
    assert res_secret.success is False
    assert "TOOL BLOCKED BY GUARDRAIL" in res_secret.error
    assert called == []

    res_trav = reg.dispatch("read_file", {"file_path": "../../etc/passwd"}, caller_agent="filesystem")
    assert res_trav.success is False
    assert "TOOL BLOCKED BY GUARDRAIL" in res_trav.error
    assert called == []


def test_tts_speak_tool_registration_and_dispatch(guardrails):
    tts_service = TTSService(enabled=False)
    reg = ToolRegistry(guardrails=guardrails)

    def tts_speak(text: str) -> ToolResult:
        tts_service.speak(text)
        return ToolResult(success=True, output="Enqueued speech output.")

    reg.register(
        "tts_speak",
        tts_speak,
        {
            "name": "tts_speak",
            "description": "Speaks text output using TTS voice engine.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    )

    res = reg.dispatch("tts_speak", {"text": "Hello Sir Anton"}, caller_agent="voice")
    assert res.success is True
    assert "Enqueued" in res.output
