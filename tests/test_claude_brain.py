import asyncio
import threading

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

from bt7274.brain import Activity, ClaudeCodeBrain, SetupError, create_brain  # noqa: E402
from bt7274.config import Settings  # noqa: E402
from bt7274.memory import Exchange, Memory  # noqa: E402
from bt7274.tools import Tool, Toolbox  # noqa: E402


def text_event(kind, **fields):
    return sdk.StreamEvent(uuid="u", session_id="s", event={"type": kind, **fields})


def delta(text):
    return text_event("content_block_delta", delta={"type": "text_delta", "text": text})


def block_start(kind="text"):
    return text_event("content_block_start", content_block={"type": kind})


def result(is_error=False, text=None):
    return sdk.ResultMessage(
        subtype="error_during_execution" if is_error else "success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=is_error,
        num_turns=1,
        session_id="s",
        result=text,
    )


class FakeClaude:
    """Stands in for ClaudeSDKClient; each query plays the next scripted reply."""

    instances: list["FakeClaude"] = []

    def __init__(self, options, replies):
        self.options = options
        self.replies = replies
        self.queries = []
        self.interrupted = threading.Event()
        self.disconnected = False
        self.permission_modes = []
        FakeClaude.instances.append(self)

    async def connect(self):
        pass

    async def query(self, text):
        self.queries.append(text)

    async def receive_response(self):
        for message in self.replies.pop(0):
            if message == "wait":
                while not self.interrupted.is_set():
                    await asyncio.sleep(0.01)
                continue
            yield message

    async def interrupt(self):
        self.interrupted.set()

    async def disconnect(self):
        self.disconnected = True

    async def set_permission_mode(self, mode):
        self.permission_modes.append(mode)


def make_brain(*replies, memory=None, toolbox=None):
    FakeClaude.instances.clear()
    scripted = list(replies)
    return ClaudeCodeBrain(
        "sonnet",
        memory or Memory.load(None),
        toolbox or Toolbox([]),
        client_factory=lambda options: FakeClaude(options, scripted),
    )


def test_streams_text_and_records_the_exchange():
    memory = Memory.load(None)
    brain = make_brain(
        [block_start(), delta("Affirmative, "), delta("Pilot."), result()], memory=memory
    )

    assert list(brain.reply("Status?")) == ["Affirmative, ", "Pilot."]
    assert memory.exchanges[-1].bt == "Affirmative, Pilot."
    assert FakeClaude.instances[0].queries == ["Status?"]


def test_separates_text_either_side_of_a_tool_call():
    brain = make_brain(
        [block_start(), delta("Checking."), block_start("tool_use"), block_start(), delta("Done.")]
        + [result()]
    )
    assert "".join(brain.reply("Run it")) == "Checking. Done."


def test_reports_each_tool_step():
    use = sdk.AssistantMessage(
        content=[sdk.ToolUseBlock(id="t1", name="Bash", input={"command": "ls"})], model="m"
    )
    done = sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="t1", is_error=True)])
    brain = make_brain([use, done, delta("No luck."), result()])

    assert list(brain.reply("List")) == [
        Activity("t1", "running", "Running command", "ls"),
        Activity("t1", "error"),
        "No luck.",
    ]


def test_hides_claude_codes_housekeeping():
    use = sdk.AssistantMessage(
        content=[sdk.ToolUseBlock(id="h1", name="ToolSearch", input={"query": "x"})], model="m"
    )
    done = sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="h1")])
    brain = make_brain([use, done, delta("Ready."), result()])
    assert list(brain.reply("Go")) == ["Ready."]


def test_ignores_subagent_text():
    sub = sdk.StreamEvent(
        uuid="u",
        session_id="s",
        event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "inner"}},
        parent_tool_use_id="tool-1",
    )
    brain = make_brain([sub, delta("Outer."), result()])
    assert "".join(brain.reply("Go")) == "Outer."


def test_errors_are_raised_and_not_recorded():
    memory = Memory.load(None)
    brain = make_brain([delta("Half"), result(is_error=True, text="boom")], memory=memory)

    with pytest.raises(RuntimeError, match="boom"):
        list(brain.reply("Go"))
    assert memory.exchanges == []


def test_sign_in_problems_get_a_plain_message():
    failed = sdk.AssistantMessage(content=[], model="sonnet", error="authentication_failed")
    brain = make_brain([failed, result()])
    with pytest.raises(RuntimeError, match="log in"):
        list(brain.reply("Hello"))


def test_stopping_mid_reply_interrupts_claude_code():
    memory = Memory.load(None)
    brain = make_brain([delta("Long answer"), "wait", result()], memory=memory)

    reply = brain.reply("Talk")
    assert next(reply) == "Long answer"
    reply.close()

    assert FakeClaude.instances[0].interrupted.is_set()
    assert memory.exchanges == []


def test_options_carry_persona_memory_and_bt_tools():
    memory = Memory.load(None)
    memory.add_fact("The Pilot's name is Jack.")
    memory.exchanges.append(Exchange("Hi BT", "Hello, Pilot."))
    tool = Tool("get_time", "Time.", {"type": "object", "properties": {}}, lambda: {})
    brain = make_brain([result()], memory=memory, toolbox=Toolbox([tool]))
    list(brain.reply("x"))

    options = FakeClaude.instances[0].options
    assert options.model == "sonnet"
    assert "Jack" in options.system_prompt and "Pilot: Hi BT" in options.system_prompt
    assert "mcp__bt__get_time" in options.allowed_tools
    assert options.setting_sources == []
    assert brain.label == "Claude Code sonnet"


def test_forget_starts_a_fresh_session():
    brain = make_brain([result()], [result()])
    list(brain.reply("one"))
    brain.forget()
    list(brain.reply("two"))

    first, second = FakeClaude.instances
    assert first.disconnected and second.queries == ["two"]


def test_create_brain_builds_the_claude_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(ClaudeCodeBrain, "_warm_up", lambda self: None)  # no real Claude Code
    settings = Settings(backend="claude", claude_cwd=tmp_path)
    brain = create_brain(settings, Memory.load(None), Toolbox([]))
    assert isinstance(brain, ClaudeCodeBrain)
    assert brain.cwd == tmp_path and brain.model == ""
    assert "default model" in brain.label


def test_unknown_backend_lists_claude():
    with pytest.raises(SetupError, match="claude"):
        create_brain(Settings(backend="nope"), Memory.load(None), Toolbox([]))


def test_permissions_change_inside_the_running_session():
    brain = make_brain([result()], [result()])
    list(brain.reply("one"))
    brain.set_permissions("auto")
    list(brain.reply("two"))

    (session,) = FakeClaude.instances  # same session, so BT keeps the conversation
    assert session.permission_modes == ["auto"]
    assert brain.permission_mode == "auto"


def test_unknown_permission_mode_is_refused():
    brain = make_brain()
    with pytest.raises(ValueError):
        brain.set_permissions("everything")
