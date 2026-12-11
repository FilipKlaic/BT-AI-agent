"""
BT's brain: the language model backends.

Every backend streams the reply text as it arrives, runs any tools the model asks
for (reporting each step as an `Activity`, so the browser can show BT at work), and
only records an exchange once it succeeded, so errors never end up in the conversation
history.
"""

import asyncio
import json
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import CLAUDE_PERSONA, PERMISSION_MODES, PERSONA, Settings
from .memory import Memory
from .tools import Toolbox

# Upper bound on tool call round trips within a single reply.
MAX_TOOL_ROUNDS = 5
MAX_OUTPUT_TOKENS = 1024
# Claude Code works in longer loops (search, read, run, check), so it gets more room.
MAX_AGENT_TURNS = 25
# Claude Code tools that only look and never change anything: allowed without asking.
READ_ONLY_TOOLS = ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]

TRANSCRIBE_PROMPT = (
    "The speaker is talking to BT-7274, an AI they address as 'BT' (said 'bee tee'). "
    "Transcribe exactly what is said in this recording, in the language spoken. "
    "Reply with the transcript only. If nothing intelligible is said, reply NO_SPEECH."
)


class SetupError(Exception):
    """Configuration problem that should be shown to the user as-is."""


@dataclass
class Activity:
    """
    One step BT takes while answering, e.g. running a command. `reply()` yields these
    between the text chunks: first with status "running", then again with the same id
    once the step is "done" or hit an "error" (title and detail only on the first).
    """

    id: str
    status: str
    title: str = ""
    detail: str = ""

    def as_event(self) -> dict[str, Any]:
        return {"type": "activity", **asdict(self)}


# How each tool reads in the activity log: a title, and which argument says what it's on.
TOOL_TITLES: dict[str, tuple[str, str | None]] = {
    "Bash": ("Running command", "command"),
    "Read": ("Reading file", "file_path"),
    "Write": ("Writing file", "file_path"),
    "Edit": ("Editing file", "file_path"),
    "NotebookEdit": ("Editing notebook", "notebook_path"),
    "Glob": ("Finding files", "pattern"),
    "Grep": ("Searching files", "pattern"),
    "WebSearch": ("Searching the web", "query"),
    "WebFetch": ("Reading web page", "url"),
    "Agent": ("Sending a sub-agent", "description"),
    "Task": ("Sending a sub-agent", "description"),
    "TodoWrite": ("Planning", None),
    "get_time": ("Checking the time", None),
    "system_status": ("Checking system status", None),
    "set_timer": ("Setting timer", "label"),
    "get_weather": ("Checking weather", "location"),
    "open_url": ("Opening link", "url"),
    "open_app": ("Opening app", "name"),
    "remember": ("Storing in memory", "fact"),
}
MAX_DETAIL = 240
# Claude Code's own housekeeping (loading tool definitions), not something BT does.
HIDDEN_TOOLS = {"ToolSearch"}


def describe_tool(call_id: str, name: str, args: dict[str, Any] | None) -> Activity:
    args = args or {}
    name = name.removeprefix("mcp__bt__")
    title, key = TOOL_TITLES.get(name, (name.replace("_", " ").capitalize(), None))
    if key is None and name not in TOOL_TITLES:
        key = next((k for k, v in args.items() if isinstance(v, str)), None)
    detail = str(args.get(key, "")) if key else ""
    detail = detail.replace(str(Path.home()), "~").strip()
    if len(detail) > MAX_DETAIL:
        detail = detail[: MAX_DETAIL - 1] + "…"
    return Activity(call_id, "running", title, detail)


def finished(call_id: str, result: Any) -> Activity:
    failed = isinstance(result, dict) and "error" in result
    return Activity(call_id, "error" if failed else "done")


class Brain:
    def __init__(
        self,
        model: str,
        memory: Memory,
        toolbox: Toolbox,
        history_turns: int,
        persona: str = PERSONA,
    ):
        self.model = model
        self.memory = memory
        self.toolbox = toolbox
        self.history_turns = history_turns
        self.persona = persona

    @property
    def label(self) -> str:
        return self.model

    def system_prompt(self) -> str:
        if not self.memory.facts:
            return self.persona
        facts = "\n".join(f"- {fact}" for fact in self.memory.facts)
        return f"{self.persona}\n\nWhat you know about the Pilot:\n{facts}"

    def reply(self, text: str) -> Iterator[str | Activity]:
        """Stream BT's reply to `text`: chunks of text, with an `Activity` per tool step."""
        raise NotImplementedError

    def forget(self):
        """Drop the conversation history held for this session."""
        raise NotImplementedError


class GeminiBrain(Brain):
    def __init__(
        self,
        api_key: str,
        model: str,
        memory: Memory,
        toolbox: Toolbox,
        history_turns: int = 10,
        client: Any = None,
        persona: str = PERSONA,
    ):
        super().__init__(model, memory, toolbox, history_turns, persona)
        from google import genai
        from google.genai import types

        self._types = types
        self._client = client or genai.Client(api_key=api_key)
        # One list of Contents per exchange, so trimming never splits a tool call from its result.
        self._turns = [
            [self._text("user", item.pilot), self._text("model", item.bt)]
            for item in memory.exchanges[-history_turns:]
        ]
        declarations = [
            types.FunctionDeclaration(
                name=tool.name, description=tool.description, parameters_json_schema=tool.parameters
            )
            for tool in toolbox
        ]
        self._tools = [types.Tool(function_declarations=declarations)] if declarations else None

    @property
    def label(self) -> str:
        return f"Gemini {self.model.removeprefix('models/')}"

    def _text(self, role: str, text: str):
        return self._types.Content(role=role, parts=[self._types.Part.from_text(text=text)])

    def _thinking_config(self):
        # Thinking adds latency and its tokens count against max_output_tokens, which used
        # to cut replies short. BT answers in a sentence or two, so keep it off or minimal.
        name = self.model.removeprefix("models/")
        if name.startswith("gemini-2.5-flash"):
            return self._types.ThinkingConfig(thinking_budget=0)
        if name.startswith("gemini-3"):
            return self._types.ThinkingConfig(thinking_level=self._types.ThinkingLevel.LOW)
        return None

    def _config(self):
        return self._types.GenerateContentConfig(
            system_instruction=self.system_prompt(),
            max_output_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.7,
            top_p=0.8,
            tools=self._tools,
            thinking_config=self._thinking_config(),
        )

    def reply(self, text: str) -> Iterator[str | Activity]:
        types = self._types
        history = [content for turn in self._turns[-self.history_turns :] for content in turn]
        turn = [self._text("user", text)]
        spoken: list[str] = []

        for round_ in range(MAX_TOOL_ROUNDS):
            parts, calls = [], []
            stream = self._client.models.generate_content_stream(
                model=self.model, contents=history + turn, config=self._config()
            )
            for chunk in stream:
                content = chunk.candidates[0].content if chunk.candidates else None
                for part in (content.parts if content else None) or []:
                    # Keep every part as-is: some carry thought signatures the API wants back.
                    parts.append(part)
                    if part.function_call:
                        calls.append(part.function_call)
                    elif part.text and not part.thought:
                        spoken.append(part.text)
                        yield part.text
            if parts:
                turn.append(types.Content(role="model", parts=parts))
            if not calls:
                break
            results = []
            for index, call in enumerate(calls):
                step = describe_tool(call.id or f"{round_}-{index}", call.name, call.args)
                yield step
                response = self.toolbox.call(call.name, call.args)
                yield finished(step.id, response)
                results.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response=response
                        )
                    )
                )
            turn.append(types.Content(role="user", parts=results))

        reply = "".join(spoken).strip()
        if reply and turn[-1].role == "model":
            self._turns.append(turn)
            self.memory.add_exchange(text, reply)

    def transcribe(self, audio: bytes, mime_type: str = "audio/wav") -> str:
        """Turn a voice recording into text, so the web app needs no local speech model."""
        response = self._client.models.generate_content(
            model=self.model,
            contents=[
                self._types.Part.from_bytes(data=audio, mime_type=mime_type),
                TRANSCRIBE_PROMPT,
            ],
            config=self._types.GenerateContentConfig(
                temperature=0, thinking_config=self._thinking_config()
            ),
        )
        text = (response.text or "").strip()
        return "" if text.strip(".").upper() == "NO_SPEECH" else text

    def forget(self):
        self._turns.clear()


class OllamaBrain(Brain):
    """Local models through Ollama (https://ollama.com), for running BT offline."""

    def __init__(
        self,
        host: str,
        model: str,
        memory: Memory,
        toolbox: Toolbox,
        history_turns: int = 10,
        http: httpx.Client | None = None,
        persona: str = PERSONA,
    ):
        super().__init__(model, memory, toolbox, history_turns, persona)
        self.host = host
        self._http = http or httpx.Client(base_url=host, timeout=httpx.Timeout(120, connect=5))
        self._turns: list[list[dict[str, Any]]] = [
            [{"role": "user", "content": item.pilot}, {"role": "assistant", "content": item.bt}]
            for item in memory.exchanges[-history_turns:]
        ]
        self._tool_specs = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in toolbox
        ]
        # Not every local model supports tools; switched off on the first refusal.
        self._use_tools = bool(self._tool_specs)

    @property
    def label(self) -> str:
        return f"Ollama {self.model}"

    def reply(self, text: str) -> Iterator[str | Activity]:
        history = [message for turn in self._turns[-self.history_turns :] for message in turn]
        turn: list[dict[str, Any]] = [{"role": "user", "content": text}]
        spoken: list[str] = []

        for round_ in range(MAX_TOOL_ROUNDS):
            messages = [{"role": "system", "content": self.system_prompt()}, *history, *turn]
            content, calls = "", []
            for message in self._stream(messages):
                if message.get("content"):
                    content += message["content"]
                    spoken.append(message["content"])
                    yield message["content"]
                calls.extend(message.get("tool_calls") or [])
            assistant: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                assistant["tool_calls"] = calls
            turn.append(assistant)
            if not calls:
                break
            for index, call in enumerate(calls):
                function = call["function"]
                step = describe_tool(
                    f"{round_}-{index}", function["name"], function.get("arguments")
                )
                yield step
                result = self.toolbox.call(function["name"], function.get("arguments"))
                yield finished(step.id, result)
                turn.append(
                    {"role": "tool", "tool_name": function["name"], "content": json.dumps(result)}
                )

        reply = "".join(spoken).strip()
        if reply and turn[-1]["role"] == "assistant":
            self._turns.append(turn)
            self.memory.add_exchange(text, reply)

    def _stream(self, messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.7, "top_p": 0.8},
        }
        if self._use_tools:
            payload["tools"] = self._tool_specs
        try:
            with self._http.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    body = response.read().decode(errors="replace")
                    if self._use_tools and "does not support tools" in body:
                        self._use_tools = False
                        yield from self._stream(messages)
                        return
                    raise RuntimeError(f"Ollama returned {response.status_code}: {body.strip()}")
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(f"Ollama: {data['error']}")
                    yield data.get("message") or {}
                    if data.get("done"):
                        return
        except httpx.ConnectError as error:
            raise RuntimeError(
                f"Could not reach Ollama at {self.host}. Is it running (`ollama serve`)?"
            ) from error

    def forget(self):
        self._turns.clear()


_DONE = object()


class ClaudeCodeBrain(Brain):
    """
    Claude through Claude Code, on the Pilot's own subscription: no API key needed.

    The Claude Agent SDK runs Claude Code in the background, signed in the way the
    `claude` command is, with whatever model the Pilot picks. On top of BT's own tools
    he gets Claude Code's: shell commands, files and web search. One Claude Code
    session lives for as long as BT does, so it keeps the conversation itself.
    """

    def __init__(
        self,
        model: str,
        memory: Memory,
        toolbox: Toolbox,
        history_turns: int = 10,
        permission_mode: str = "default",
        cwd: Path | None = None,
        client_factory: Callable[[Any], Any] | None = None,
        persona: str = CLAUDE_PERSONA,
    ):
        super().__init__(model, memory, toolbox, history_turns, persona)
        import claude_agent_sdk as sdk

        self._sdk = sdk
        self.permission_mode = permission_mode
        self.cwd = cwd or Path.home()
        self._client_factory = client_factory or sdk.ClaudeSDKClient
        self._client: Any = None
        self._server = sdk.create_sdk_mcp_server(
            "bt", tools=[self._sdk_tool(tool) for tool in toolbox]
        )
        # The SDK is async and BT is not: it gets an event loop of its own on a thread.
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="claude-code", daemon=True).start()
        self._lock = asyncio.Lock()
        self._warm_up()

    @property
    def label(self) -> str:
        return f"Claude Code {self.model or '(your default model)'}"

    def _sdk_tool(self, tool):
        toolbox = self.toolbox

        async def handler(args: dict[str, Any]) -> dict[str, Any]:
            result = await asyncio.to_thread(toolbox.call, tool.name, args)
            content = {"content": [{"type": "text", "text": json.dumps(result)}]}
            return content | ({"is_error": True} if "error" in result else {})

        return self._sdk.tool(tool.name, tool.description, tool.parameters)(handler)

    def system_prompt(self) -> str:
        # The session only starts once, so seed it with how the last one ended.
        prompt = super().system_prompt()
        recent = self.memory.exchanges[-self.history_turns :]
        if not recent:
            return prompt
        log = "\n".join(f"Pilot: {item.pilot}\nBT: {item.bt}" for item in recent)
        return f"{prompt}\n\nYour last conversation with the Pilot:\n{log}"

    def _options(self):
        return self._sdk.ClaudeAgentOptions(
            model=self.model or None,
            system_prompt=self.system_prompt(),
            mcp_servers={"bt": self._server},
            allowed_tools=[f"mcp__bt__{tool.name}" for tool in self.toolbox] + READ_ONLY_TOOLS,
            permission_mode=self.permission_mode,
            cwd=str(self.cwd),
            # Not the Pilot's own hooks, plugins and CLAUDE.md files: BT starts clean and fast.
            setting_sources=[],
            include_partial_messages=True,
            max_turns=MAX_AGENT_TURNS,
        )

    async def _connect(self):
        async with self._lock:
            if self._client is None:
                client = self._client_factory(self._options())
                await client.connect()
                self._client = client
            return self._client

    def _warm_up(self):
        # Starting Claude Code takes a moment; do it now rather than on the first message.
        # A failure here is raised again, with its message, when BT is first spoken to.
        asyncio.run_coroutine_threadsafe(self._connect(), self._loop)

    async def _run(self, text: str, chunks: queue.Queue):
        sdk = self._sdk
        try:
            client = await self._connect()
            await client.query(text)
            spoke = False
            hidden: set[str] = set()
            async for message in client.receive_response():
                if isinstance(message, sdk.StreamEvent) and message.parent_tool_use_id is None:
                    event = message.event
                    if event.get("type") == "content_block_start" and spoke:
                        # Text either side of a tool call would otherwise run together.
                        if event.get("content_block", {}).get("type") == "text":
                            chunks.put(" ")
                    elif event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            spoke = True
                            chunks.put(delta["text"])
                elif isinstance(message, sdk.AssistantMessage):
                    if message.error:
                        raise RuntimeError(CLAUDE_ERRORS.get(message.error, message.error))
                    if message.parent_tool_use_id is None:
                        for block in message.content:
                            if not isinstance(block, sdk.ToolUseBlock):
                                continue
                            if block.name in HIDDEN_TOOLS:
                                hidden.add(block.id)
                            else:
                                chunks.put(describe_tool(block.id, block.name, block.input))
                elif isinstance(message, sdk.UserMessage) and isinstance(message.content, list):
                    for block in message.content:
                        if (
                            isinstance(block, sdk.ToolResultBlock)
                            and block.tool_use_id not in hidden
                        ):
                            status = "error" if block.is_error else "done"
                            chunks.put(Activity(block.tool_use_id, status))
                elif isinstance(message, sdk.ResultMessage) and message.is_error:
                    raise RuntimeError(f"Claude Code: {message.result or message.subtype}")
        finally:
            chunks.put(_DONE)

    def reply(self, text: str) -> Iterator[str | Activity]:
        chunks: queue.Queue = queue.Queue()
        job = asyncio.run_coroutine_threadsafe(self._run(text, chunks), self._loop)
        spoken: list[str] = []
        try:
            while (chunk := chunks.get()) is not _DONE:
                if isinstance(chunk, str):
                    spoken.append(chunk)
                yield chunk
            job.result()
        finally:
            if not job.done():  # the Pilot cut BT off mid-reply
                self._interrupt(job)
        reply = "".join(spoken).strip()
        if reply:
            self.memory.add_exchange(text, reply)

    def _interrupt(self, job):
        async def stop():
            if self._client is not None:
                await self._client.interrupt()

        try:
            asyncio.run_coroutine_threadsafe(stop(), self._loop).result(timeout=5)
            job.result(timeout=10)
        except Exception:
            # Leftovers from a reply that wouldn't stop must not leak into the next one.
            self._reset()

    def _reset(self):
        async def close(client):
            try:
                await client.disconnect()
            except Exception:
                pass

        client, self._client = self._client, None
        if client is not None:
            asyncio.run_coroutine_threadsafe(close(client), self._loop)

    def set_permissions(self, mode: str):
        """Change how freely BT may act, keeping the conversation going."""
        if mode not in PERMISSION_MODES:
            raise ValueError(f"Unknown permission mode: {mode}")
        self.permission_mode = mode

        async def apply():
            if self._client is not None:
                await self._client.set_permission_mode(mode)

        try:
            asyncio.run_coroutine_threadsafe(apply(), self._loop).result(timeout=10)
        except Exception:
            # Couldn't change it in place: start a fresh session, which uses the new mode.
            self._reset()
            self._warm_up()

    def forget(self):
        self._reset()
        self._warm_up()


CLAUDE_ERRORS = {
    "authentication_failed": "Claude Code is not signed in. Run `claude` and log in, Pilot.",
    "billing_error": "Claude Code reports a billing problem with your account, Pilot.",
    "rate_limit": "Neural link at capacity: your Claude usage limit is reached. Stand by.",
}


def create_brain(settings: Settings, memory: Memory, toolbox: Toolbox) -> Brain:
    if settings.backend == "gemini":
        if not settings.gemini_api_key:
            raise SetupError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                "(https://aistudio.google.com/apikey), or run with --backend ollama."
            )
        return GeminiBrain(
            settings.gemini_api_key, settings.model, memory, toolbox, settings.history_turns
        )
    if settings.backend == "ollama":
        return OllamaBrain(
            settings.ollama_host, settings.model, memory, toolbox, settings.history_turns
        )
    if settings.backend == "claude":
        try:
            import claude_agent_sdk  # noqa: F401
        except ImportError as error:
            raise SetupError(
                "The Claude Code backend needs the Claude Agent SDK: uv sync --extra claude"
            ) from error
        return ClaudeCodeBrain(
            settings.model,
            memory,
            toolbox,
            settings.history_turns,
            permission_mode=settings.claude_permissions,
            cwd=settings.claude_cwd,
        )
    raise SetupError(f"Unknown backend '{settings.backend}'. Use 'gemini', 'ollama' or 'claude'.")
