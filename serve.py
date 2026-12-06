#!/usr/bin/env python3
"""PLE plan-once harness (v3).

A small original client for serve protocol v1:
one short read-only plan, one worker loop with polling observation masking,
one code gate, at most one fix. The state card is injected only before that fix.
Streaming is off unless USE_STREAMING=1.
Not a copy of the official sample, and not yet run under Harbor.

The evaluator injects OPENAI_BASE_URL, OPENAI_API_KEY, and MODEL_NAME.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import gates

try:
    import websockets
except ImportError:  # pragma: no cover
    websockets = None

WRAP_UP_SEC = 240
SHORT_TASK_SEC = 900
PLAN_CAP_SEC = 12 * 60
FIX_MIN_SEC = 8 * 60
MAX_PLAN_ROUNDS = 6
MAX_WORKER_ROUNDS = int(os.environ.get("MAX_WORKER_ROUNDS", "80"))
MAX_NUDGES = 3
RESULT_CHARS = 20_000
PREVIEW_FILES = 8
PREVIEW_CHARS = 2_000
CALL_CAP_SEC = 900
RETRY_WAITS = (5, 15, 30, 60, 120)
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Off until a tool-using dev task shows the second turn still works.
# USE_STREAMING=1 retries once without streaming on stream/thought/signature 400s.
USE_STREAMING = os.environ.get("USE_STREAMING", "0") != "0"

# Single-task context hygiene & ablation toggles (no extra model calls)
ENABLE_MASKING = os.environ.get("ENABLE_MASKING", "1") != "0"
MASK_KEEP_LAST = max(1, int(os.environ.get("MASK_KEEP_LAST", "8")))
MASK_POLLING = max(1, int(os.environ.get("MASK_POLLING", "6")))
MASK_MIN_CHARS = 260
ENABLE_STATE_CARD = os.environ.get("ENABLE_STATE_CARD", "1") != "0"

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".py", ".yml", ".yaml", ".tsv"}
PRIORITY_KEYWORDS = (
    "readme",
    "instruction",
    "prompt",
    "spec",
    "basis",
    "criteria",
    "requirement",
    "scope",
    "brief",
    "overview",
    "summary",
    "design",
    "index",
    "schedule",
)


class Cancelled(Exception):
    pass


@dataclass
class ToolCallFunction:
    name: str = ""
    arguments: str = ""


@dataclass
class ToolCallItem:
    id: str = ""
    type: str = "function"
    function: ToolCallFunction = field(default_factory=ToolCallFunction)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }
        for k, v in self.extra.items():
            if k not in data:
                data[k] = v
        return data


@dataclass
class ModelTurn:
    content: str
    tool_calls: list[ToolCallItem]
    finish_reason: str | None
    raw_assistant_dict: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class ToolObsMeta:
    tool: str
    target: str
    exit_code: int | None = None
    output_bytes: int = 0
    err_tail: str = ""

    def placeholder(self) -> str:
        t = self.target.replace("\n", " ").strip()
        if len(t) > 100:
            t = t[:97] + "..."
        if self.tool == "read_file":
            return f"[masked read_file path={t} bytes={self.output_bytes} — file stays on disk; re-read if needed]"
        if self.tool == "write_file":
            return f"[masked write_file path={t} bytes={self.output_bytes}]"
        if self.tool == "bash":
            code = "unknown" if self.exit_code is None else str(self.exit_code)
            if self.exit_code not in (None, 0) and self.err_tail:
                err = self.err_tail.replace("\n", " ").strip()[:150]
                return f'[masked bash cmd="{t}" exit={code} bytes={self.output_bytes} err="{err}"]'
            return f'[masked bash cmd="{t}" exit={code} bytes={self.output_bytes}]'
        return f"[masked {self.tool} target={t} bytes={self.output_bytes}]"


class ObservationMasker:
    """SWE-agent style LastNObservations with polling to preserve prompt cache.

    Never mutates the underlying message log; returns a masked view for the API call.
    """

    def __init__(self, keep_last: int = MASK_KEEP_LAST, polling: int = MASK_POLLING) -> None:
        self.keep_last = max(1, keep_last)
        self.polling = max(1, polling)
        self.watermark = 0
        self.meta_by_id: dict[str, ToolObsMeta] = {}

    def record(self, tool_call_id: str, meta: ToolObsMeta) -> None:
        self.meta_by_id[tool_call_id] = meta

    def build_view(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        total_obs = len(tool_indices)
        if total_obs - self.watermark >= self.keep_last + self.polling:
            self.watermark = total_obs - self.keep_last
        if self.watermark <= 0:
            return messages

        mask_set = set(tool_indices[: self.watermark])
        view: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if idx not in mask_set:
                view.append(msg)
                continue
            content = str(msg.get("content") or "")
            if len(content) <= MASK_MIN_CHARS:
                view.append(msg)
                continue
            call_id = str(msg.get("tool_call_id") or "")
            meta = self.meta_by_id.get(call_id)
            placeholder = meta.placeholder() if meta else f"[masked tool output ({len(content.encode('utf-8'))} bytes)]"
            copied = dict(msg)
            copied["content"] = placeholder
            view.append(copied)
        return view


def last_nonempty_line(text: str, limit: int = 150) -> str:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s and not (s.startswith("[") and s.endswith("]")):
            return s[:limit]
    return ""


def clip(text: str, limit: int = RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[clipped {len(text) - limit} chars]"


def is_context_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "context" in text or "too long" in text or ("token" in text and "maximum" in text)


def shorten(messages: list[dict[str, Any]]) -> None:
    for message in messages[:-2]:
        if message.get("role") != "tool":
            continue
        content = message.get("content") or ""
        if len(content) > 1_000:
            message["content"] = content[:1_000] + "\n...[trimmed]"


def priority_key(path: str) -> tuple[int, int, str]:
    """Rank project files so specs/READMEs/criteria surface before raw data."""
    lower = path.lower()
    base = os.path.basename(lower)
    hit = 0 if any(kw in base for kw in PRIORITY_KEYWORDS) else (1 if any(kw in lower for kw in PRIORITY_KEYWORDS) else 2)
    depth = path.count("/")
    return (hit, depth, lower)


def tool_schema() -> list[dict[str, Any]]:
    def fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    string = {"type": "string"}
    return [
        fn("bash", "Run one shell command in the project directory. stdout and stderr come back together.", {"command": string}, ["command"]),
        fn("read_file", "Read a text file. Path is absolute or relative to the project directory.", {"path": string}, ["path"]),
        fn("write_file", "Create or overwrite a text file. Parent directories are created. Do not use this for symlinks.", {"path": string, "content": string}, ["path", "content"]),
    ]


READ_TOOLS = [item for item in tool_schema() if item["function"]["name"] != "write_file"]
WRITE_TOOLS = tool_schema()


class Bridge:
    """One task connection. Field names follow protocol v1, not the older stub."""

    def __init__(self, ws: Any, task: dict[str, Any]) -> None:
        limits = task.get("limits") or {}
        self.ws = ws
        self.instruction = str(task.get("instruction") or "")
        self.workdir = str(task.get("workdir") or "/app")
        timeout = limits.get("agent_timeout_sec")
        self.agent_timeout = float(timeout) if isinstance(timeout, (int, float)) else None
        self.exec_timeout = int(limits.get("exec_timeout_sec") or 600)
        self.started = time.monotonic()
        self.final_message = ""
        self.cancelled = False
        self.finished = False
        self.written: list[str] = []
        self.last_nonzero_bash: tuple[str, int, str] | None = None
        self._pending: dict[str, asyncio.Future] = {}

    def time_left(self) -> float | None:
        if self.agent_timeout is None:
            return None
        return max(0.0, self.agent_timeout - (time.monotonic() - self.started))

    async def _send(self, payload: dict[str, Any]) -> None:
        await self.ws.send(json.dumps(payload, ensure_ascii=False))

    async def reader(self) -> None:
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "replace")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "cancel":
                    self.cancelled = True
                    err = Cancelled(str(msg.get("reason") or "cancel"))
                    for fut in list(self._pending.values()):
                        if not fut.done():
                            fut.set_exception(err)
                    return
                if msg.get("type") == "result":
                    fut = self._pending.get(str(msg.get("id")))
                    if fut and not fut.done():
                        fut.set_result(msg)
        except Exception as exc:
            self.cancelled = True
            err = Cancelled(str(exc))
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(err)

    async def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.cancelled:
            raise Cancelled("cancelled")
        req_id = uuid.uuid4().hex
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        try:
            await self._send({"id": req_id, **payload})
            timeout = float(payload.get("timeout_sec") or 120) + 30
            left = self.time_left()
            if left is not None:
                timeout = min(timeout, max(5.0, left))
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(req_id, None)

    async def log(self, text: str) -> None:
        if self.finished:
            return
        await self._send({"type": "log", "text": text[:4000]})

    async def usage(self, inp: int, out: int, cache: int = 0) -> None:
        await self._send(
            {
                "type": "usage",
                "model": os.environ.get("MODEL_NAME") or None,
                "input_tokens": max(0, int(inp)),
                "output_tokens": max(0, int(out)),
                "cache_read_tokens": max(0, int(cache)),
            }
        )

    async def done(self, text: str) -> None:
        if self.finished:
            return
        self.finished = True
        self.final_message = (text or self.final_message or "stopped before a summary").strip()
        await self._send({"type": "done", "final_message": self.final_message})

    async def error(self, message: str) -> None:
        if self.finished:
            return
        self.finished = True
        await self._send({"type": "error", "message": message[:4000]})

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        timeout_sec = max(1, min(int(timeout_sec), self.exec_timeout, 600))
        return await self.request({"type": "exec", "command": command, "timeout_sec": timeout_sec})

    async def read_text(self, path: str) -> str:
        msg = await self.request({"type": "read_file", "path": path})
        if msg.get("ok") is False:
            return "ERROR: " + clip(json.dumps(msg, ensure_ascii=False)[:2000])
        raw = base64.b64decode(msg.get("content_b64") or "")
        return clip(raw.decode("utf-8", "replace"))

    async def write_text(self, path: str, content: str) -> str:
        data = content.encode("utf-8")
        if not data:
            data = b""
        step = 1_000_000
        pieces = [data[i : i + step] for i in range(0, max(len(data), 1), step)]
        last = ""
        for index, piece in enumerate(pieces):
            msg = await self.request(
                {
                    "type": "write_file",
                    "path": path,
                    "content_b64": base64.b64encode(piece).decode("ascii"),
                    "append": index > 0,
                }
            )
            if msg.get("ok") is False:
                return "ERROR: " + clip(json.dumps(msg, ensure_ascii=False)[:2000])
            last = f"wrote {path} ({msg.get('size', len(piece))} bytes)"
        self.written.append(path)
        return last


def build_state_card(
    written: list[str],
    planned: list[str] | None = None,
    gate_issues: list[str] | None = None,
    last_nonzero_bash: tuple[str, int, str] | None = None,
) -> str:
    """Build a compact, code-authored state card (never written to disk)."""
    lines: list[str] = ["[STATE_CARD]"]
    if planned:
        lines.append("planned_deliverables: " + ", ".join(planned[:10]))
    dedup_written: list[str] = []
    for p in written:
        if p not in dedup_written:
            dedup_written.append(p)
    lines.append("written_via_tool: " + (", ".join(dedup_written[:12]) if dedup_written else "(none)"))
    if gate_issues is not None:
        lines.append("gate_status: " + ("PASS" if not gate_issues else "; ".join(gate_issues[:6])))
    if last_nonzero_bash is not None:
        cmd, code, err = last_nonzero_bash
        cmd_short = cmd.replace("\n", " ").strip()[:80]
        err_short = err.replace("\n", " ").strip()[:120]
        lines.append(f'last_nonzero_bash: exit={code} cmd="{cmd_short}" err="{err_short}"')
    return clip("\n".join(lines), 800)


def system_prompt(workdir: str) -> str:
    return (
        "You are a physical engineer working in a Linux container with no internet. "
        f"The project directory is {workdir}. "
        "Read the task and the files it names before editing. "
        "Do calculations in code, not by hand, when a script can do them; "
        "run your scripts and fix any non-zero exit before finalizing deliverables. "
        "Write a long deliverable with a short bash or python script, not by pasting the whole file into write_file. "
        "Write each deliverable to the exact path the task names. Do not create symlinks. "
        "When the work is on disk and checked, stop calling tools and reply with a short summary: "
        "each deliverable path and the key result."
    )


def _turn_from_non_stream(response: Any) -> ModelTurn | None:
    if not response.choices:
        return None
    choice = response.choices[0]
    msg = choice.message
    # model_dump keeps provider fields such as Gemini thought signatures.
    raw_dict = msg.model_dump(exclude_none=True)
    raw_dict["role"] = "assistant"
    calls: list[ToolCallItem] = []
    for raw_call in list(msg.tool_calls or []):
        d = raw_call.model_dump(exclude_none=True) if hasattr(raw_call, "model_dump") else {}
        extra = {k: v for k, v in d.items() if k not in {"id", "type", "function"}}
        calls.append(
            ToolCallItem(
                id=str(raw_call.id),
                type=str(getattr(raw_call, "type", "function") or "function"),
                function=ToolCallFunction(
                    name=str(raw_call.function.name or ""),
                    arguments=str(raw_call.function.arguments or ""),
                ),
                extra=extra,
            )
        )
    usage = getattr(response, "usage", None)
    inp = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    out = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    cache = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    return ModelTurn(
        content=(msg.content or "").strip(),
        tool_calls=calls,
        finish_reason=getattr(choice, "finish_reason", None),
        raw_assistant_dict=raw_dict,
        prompt_tokens=inp,
        completion_tokens=out,
        cached_tokens=cache,
    )


async def _collect_stream(stream: Any, bridge: Bridge, deadline: float) -> ModelTurn | None:
    content_parts: list[str] = []
    tool_acc: dict[int, ToolCallItem] = {}
    extra_msg_fields: dict[str, Any] = {}
    finish_reason: str | None = None
    inp = out = cache = 0
    saw_choice = False

    aiter = stream.__aiter__()
    while True:
        if bridge.cancelled:
            raise Cancelled("cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError("model stream exceeded the turn budget")
        try:
            chunk = await asyncio.wait_for(aiter.__anext__(), timeout=min(1.0, remaining))
        except StopAsyncIteration:
            break
        except asyncio.TimeoutError:
            continue

        usage = getattr(chunk, "usage", None)
        if usage is not None:
            inp = int(getattr(usage, "prompt_tokens", 0) or 0)
            out = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            cache = int(getattr(details, "cached_tokens", 0) or 0)

        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        saw_choice = True
        choice = choices[0]
        if getattr(choice, "finish_reason", None):
            finish_reason = choice.finish_reason
        delta = getattr(choice, "delta", None)
        if delta is None:
            continue

        d_dict = delta.model_dump(exclude_none=True) if hasattr(delta, "model_dump") else {}
        for k, v in d_dict.items():
            if k not in {"role", "content", "tool_calls"}:
                extra_msg_fields[k] = v

        if getattr(delta, "content", None):
            content_parts.append(str(delta.content))

        delta_calls = getattr(delta, "tool_calls", None) or []
        d_calls_raw = d_dict.get("tool_calls") or []
        for idx_pos, dc in enumerate(delta_calls):
            tc_index = int(getattr(dc, "index", idx_pos) or 0)
            item = tool_acc.setdefault(tc_index, ToolCallItem())
            if getattr(dc, "id", None):
                item.id = str(dc.id)
            if getattr(dc, "type", None):
                item.type = str(dc.type)
            fn = getattr(dc, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    item.function.name += str(fn.name)
                if getattr(fn, "arguments", None):
                    item.function.arguments += str(fn.arguments)
            if idx_pos < len(d_calls_raw) and isinstance(d_calls_raw[idx_pos], dict):
                for k, v in d_calls_raw[idx_pos].items():
                    if k not in {"index", "id", "type", "function"}:
                        item.extra[k] = v

    if not saw_choice and not content_parts and not tool_acc:
        return None

    full_text = "".join(content_parts)
    ordered_calls = [tool_acc[i] for i in sorted(tool_acc)]
    for i, tc in enumerate(ordered_calls):
        if not tc.id:
            tc.id = f"call_{i}_{uuid.uuid4().hex[:8]}"

    raw_assistant: dict[str, Any] = {"role": "assistant"}
    if full_text:
        raw_assistant["content"] = full_text
    if ordered_calls:
        raw_assistant["tool_calls"] = [tc.to_dict() for tc in ordered_calls]
    for k, v in extra_msg_fields.items():
        if k not in raw_assistant:
            raw_assistant[k] = v

    return ModelTurn(
        content=full_text.strip(),
        tool_calls=ordered_calls,
        finish_reason=finish_reason,
        raw_assistant_dict=raw_assistant,
        prompt_tokens=inp,
        completion_tokens=out,
        cached_tokens=cache,
    )


async def dispatch(bridge: Bridge, call: ToolCallItem, allow_write: bool) -> tuple[str, ToolObsMeta]:
    name = call.function.name
    try:
        args = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        err = "ERROR: tool arguments were not valid JSON"
        return err, ToolObsMeta(tool=name, target="invalid_json", output_bytes=len(err.encode("utf-8")), err_tail=err)
    if not isinstance(args, dict):
        err = "ERROR: tool arguments must be an object"
        return err, ToolObsMeta(tool=name, target="invalid_args", output_bytes=len(err.encode("utf-8")), err_tail=err)
    try:
        if name == "bash":
            command = str(args.get("command") or "").strip()
            if not command:
                err = "ERROR: empty command"
                return err, ToolObsMeta(tool="bash", target="", exit_code=1, output_bytes=len(err), err_tail=err)
            await bridge.log("tool bash")
            msg = await bridge.exec(command)
            output = str(msg.get("output") or "")
            exit_code = msg.get("exit_code")
            notes = []
            if "exit_code" in msg:
                notes.append(f"exit={exit_code}")
            if msg.get("timed_out"):
                notes.append("timed_out")
            if msg.get("truncated"):
                notes.append("truncated")
            suffix = f"\n[{', '.join(notes)}]" if notes else ""
            rendered = clip(output + suffix)
            err_tail = last_nonempty_line(output) if exit_code not in (None, 0) else ""
            if isinstance(exit_code, int) and exit_code != 0:
                bridge.last_nonzero_bash = (command, exit_code, err_tail)
            elif exit_code == 0:
                bridge.last_nonzero_bash = None
            meta = ToolObsMeta(
                tool="bash",
                target=command,
                exit_code=exit_code if isinstance(exit_code, int) else None,
                output_bytes=len(output.encode("utf-8")),
                err_tail=err_tail,
            )
            return rendered, meta
        if name == "read_file":
            path = str(args.get("path") or "")
            await bridge.log(f"tool read {path}")
            rendered = await bridge.read_text(path)
            meta = ToolObsMeta(
                tool="read_file",
                target=path,
                output_bytes=len(rendered.encode("utf-8")),
                err_tail=rendered[:150] if rendered.startswith("ERROR:") else "",
            )
            return rendered, meta
        if name == "write_file":
            path = str(args.get("path") or "")
            if not allow_write:
                err = "ERROR: this phase is read-only"
                return err, ToolObsMeta(tool="write_file", target=path, output_bytes=len(err), err_tail=err)
            await bridge.log(f"tool write {path}")
            content = str(args.get("content") or "")
            rendered = await bridge.write_text(path, content)
            meta = ToolObsMeta(
                tool="write_file",
                target=path,
                output_bytes=len(content.encode("utf-8")),
                err_tail=rendered[:150] if rendered.startswith("ERROR:") else "",
            )
            return rendered, meta
        err = f"ERROR: unknown tool {name}"
        return err, ToolObsMeta(tool=name, target="", output_bytes=len(err), err_tail=err)
    except Cancelled:
        raise
    except Exception as exc:
        err = f"ERROR: {type(exc).__name__}: {exc}"[:4000]
        return err, ToolObsMeta(tool=name, target=str(args.get("path") or args.get("command") or ""), output_bytes=len(err.encode("utf-8")), err_tail=err[:150])


async def _drop(task: asyncio.Task) -> None:
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


async def call_model(
    bridge: Bridge,
    client: Any,
    messages: list[dict],
    tools: list[dict] | None,
    tool_choice: str,
) -> ModelTurn | None:
    from openai import APIConnectionError, APIStatusError

    waits = list(RETRY_WAITS)
    trimmed = False
    use_stream = USE_STREAMING
    include_usage = True
    req_messages = messages

    while True:
        if bridge.cancelled:
            raise Cancelled("cancelled")
        left = bridge.time_left()
        budget = float(CALL_CAP_SEC)
        if left is not None:
            budget = max(45.0, min(float(CALL_CAP_SEC), left - 30))
        deadline = time.monotonic() + budget

        kwargs: dict[str, Any] = {
            "model": os.environ.get("MODEL_NAME") or "model",
            "messages": req_messages,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        if tools and tool_choice != "none":
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        task: asyncio.Task | None = None
        try:
            if use_stream:
                stream_kwargs = dict(kwargs, stream=True)
                if include_usage:
                    stream_kwargs["stream_options"] = {"include_usage": True}
                task = asyncio.create_task(client.chat.completions.create(**stream_kwargs))
                while not task.done():
                    if bridge.cancelled:
                        await _drop(task)
                        raise Cancelled("cancelled")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        await _drop(task)
                        raise asyncio.TimeoutError("model stream connect exceeded the turn budget")
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=min(0.5, remaining))
                    except asyncio.TimeoutError:
                        continue
                stream = task.result()
                turn = await _collect_stream(stream, bridge, deadline)
            else:
                task = asyncio.create_task(client.chat.completions.create(**kwargs))
                while not task.done():
                    if bridge.cancelled:
                        await _drop(task)
                        raise Cancelled("cancelled")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        await _drop(task)
                        raise asyncio.TimeoutError("model call exceeded the turn budget")
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=min(0.5, remaining))
                    except asyncio.TimeoutError:
                        continue
                turn = _turn_from_non_stream(task.result())

            if turn is not None and (turn.prompt_tokens or turn.completion_tokens or turn.cached_tokens):
                await bridge.usage(turn.prompt_tokens, turn.completion_tokens, turn.cached_tokens)
            return turn
        except Cancelled:
            raise
        except asyncio.TimeoutError:
            raise
        except APIStatusError as exc:
            err_lower = str(exc).lower()
            if exc.status_code == 400 and use_stream and include_usage and "stream_options" in err_lower:
                include_usage = False
                continue
            if exc.status_code == 400 and use_stream and (
                "stream" in err_lower or "thought" in err_lower or "signature" in err_lower
            ):
                use_stream = False
                await bridge.log("fallback to non-streaming")
                continue
            if exc.status_code == 400 and is_context_error(exc) and not trimmed:
                req_messages = [dict(m) for m in req_messages]
                shorten(req_messages)
                trimmed = True
                continue
            if exc.status_code == 429 or exc.status_code >= 500:
                if not waits:
                    raise
                delay = waits.pop(0)
                if left is not None and left < delay + 90:
                    raise
                await bridge.log(f"retry http {exc.status_code}")
                await asyncio.sleep(delay)
                continue
            raise
        except APIConnectionError:
            if not waits:
                raise
            delay = waits.pop(0)
            if left is not None and left < delay + 90:
                raise
            await bridge.log("retry connection")
            await asyncio.sleep(delay)


async def run_phase(
    bridge: Bridge,
    client: Any,
    messages: list[dict],
    tools: list[dict],
    stop_when_left: float | None,
    max_rounds: int,
    masker: ObservationMasker | None = None,
) -> str:
    nudges = 0
    told_wrap = False
    told_low_rounds = False
    allow_write = any(item["function"]["name"] == "write_file" for item in tools)

    for round_idx in range(max_rounds):
        if bridge.cancelled:
            raise Cancelled("cancelled")
        left = bridge.time_left()
        rounds_left = max_rounds - round_idx
        time_force = left is not None and stop_when_left is not None and left <= stop_when_left
        round_force = rounds_left == 1 and max_rounds > 1
        force = time_force or round_force

        if allow_write and rounds_left == 3 and not told_low_rounds and not force:
            messages.append(
                {
                    "role": "user",
                    "content": "Only 2 tool rounds remain before wrap-up. Write and verify all final deliverable files on disk now.",
                }
            )
            told_low_rounds = True

        if force and not told_wrap:
            reason = "Time is nearly up." if time_force else "Tool-round limit reached."
            messages.append(
                {
                    "role": "user",
                    "content": f"{reason} Do not call tools. Summarize deliverable paths and key results already on disk.",
                }
            )
            told_wrap = True

        view_messages = masker.build_view(messages) if (masker is not None and ENABLE_MASKING) else messages

        try:
            turn = await call_model(bridge, client, view_messages, tools, "none" if force else "auto")
        except asyncio.TimeoutError:
            await bridge.log("model turn timed out")
            if told_wrap:
                return bridge.final_message
            messages.append(
                {
                    "role": "user",
                    "content": "The previous model call timed out. Continue from the files already on disk.",
                }
            )
            continue

        if turn is None:
            nudges += 1
            if nudges > MAX_NUDGES:
                return bridge.final_message
            messages.append({"role": "user", "content": "The last reply was empty. Continue."})
            continue

        text = turn.content
        if text:
            bridge.final_message = text
        messages.append(turn.raw_assistant_dict)
        calls = turn.tool_calls
        finish = turn.finish_reason

        if not calls:
            if force or (text and finish != "length") or nudges >= MAX_NUDGES:
                return bridge.final_message
            nudges += 1
            messages.append(
                {
                    "role": "user",
                    "content": "Continue from the cutoff. If the deliverables are done, summarize paths and stop calling tools.",
                }
            )
            continue

        nudges = 0
        for index, call in enumerate(calls):
            result, meta = await dispatch(bridge, call, allow_write)
            if masker is not None:
                masker.record(call.id, meta)
            if index == len(calls) - 1:
                tags: list[str] = []
                if bridge.time_left() is not None:
                    mins = int((bridge.time_left() or 0) // 60)
                    tags.append(f"time_left_min={mins}")
                tags.append(f"rounds_left={rounds_left - 1}")
                result += f"\n[{' '.join(tags)}]"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return bridge.final_message


async def snapshot(bridge: Bridge) -> tuple[dict[str, int], set[str], bool]:
    files_cmd = (
        "find . -type f -printf '%P\\t%s\\n' 2>/dev/null || "
        "python3 -c \"import os\n"
        "for r,_,fs in os.walk('.'):\n"
        " for f in fs:\n"
        "  p=os.path.join(r,f)\n"
        "  if not os.path.islink(p): print(os.path.relpath(p,'.')+'\\t'+str(os.path.getsize(p)))\""
    )
    links_cmd = (
        "find . -type l -printf '%P\\n' 2>/dev/null || "
        "python3 -c \"import os\n"
        "for r,ds,fs in os.walk('.'):\n"
        " for n in ds+fs:\n"
        "  p=os.path.join(r,n)\n"
        "  if os.path.islink(p): print(os.path.relpath(p,'.'))\""
    )
    files = await bridge.exec(files_cmd)
    links = await bridge.exec(links_cmd)
    truncated = bool(files.get("truncated") or links.get("truncated"))
    return (
        gates.parse_find_sizes(str(files.get("output") or "")),
        gates.parse_paths(str(links.get("output") or "")),
        truncated,
    )


async def digest(bridge: Bridge) -> str:
    listing = await bridge.exec("find . -type f -printf '%P\\n' 2>/dev/null | head -n 120 || find . -type f | sed 's|^\\./||' | head -n 120")
    names = [line.strip() for line in str(listing.get("output") or "").splitlines() if line.strip()]
    ordered = sorted(names, key=priority_key)
    lines = ["Files (prioritized, up to 80):", *[f"- {name}" for name in ordered[:80]]]
    shown = 0
    for name in ordered:
        ext = os.path.splitext(name)[1].lower()
        if ext not in TEXT_EXT:
            continue
        if shown >= PREVIEW_FILES:
            break
        body = await bridge.read_text(name)
        lines.append(f"\n## {name}\n{body[:PREVIEW_CHARS]}")
        shown += 1
    pdfs = 0
    for name in ordered:
        if not name.lower().endswith(".pdf"):
            continue
        if pdfs >= 2:
            break
        quoted = shlex.quote(name)
        msg = await bridge.exec(f"pdftotext -f 1 -l 1 -q {quoted} -", timeout_sec=30)
        text = str(msg.get("output") or "").strip()
        if text and msg.get("exit_code") == 0:
            lines.append(f"\n## {name} (page 1)\n{clip(text, PREVIEW_CHARS)}")
            pdfs += 1
    return clip("\n".join(lines), 12_000)


def plan_deadline(total: float) -> float:
    used = min(total * 0.10, float(PLAN_CAP_SEC))
    return total - used


async def solve(bridge: Bridge) -> None:
    if not os.environ.get("OPENAI_BASE_URL") or not os.environ.get("OPENAI_API_KEY"):
        await bridge.error("OPENAI_BASE_URL or OPENAI_API_KEY is not set")
        return

    from openai import AsyncOpenAI

    client = AsyncOpenAI()
    total = bridge.time_left()
    short = total is not None and total < SHORT_TASK_SEC
    try:
        before, links_before, before_trunc = await snapshot(bridge)
    except Cancelled:
        raise
    except Exception:
        before, links_before, before_trunc = {}, set(), True

    preview = ""
    if not short:
        try:
            preview = await digest(bridge)
        except Cancelled:
            raise
        except Exception:
            preview = ""

    plan = ""
    if not short and total is not None:
        await bridge.log("phase plan")
        plan_messages: list[dict] = [
            {"role": "system", "content": system_prompt(bridge.workdir) + " This phase is read-only. Do not write or delete files."},
            {"role": "user", "content": bridge.instruction},
        ]
        if preview:
            plan_messages.append({"role": "user", "content": "Project preview:\n" + preview})
        plan_messages.append(
            {
                "role": "user",
                "content": (
                    "Write a concise plan: method, checks you will run, and end with a section titled "
                    "`DELIVERABLES:` listing each exact output file path (one `- path` per line). "
                    "Do not write or modify any files in this phase."
                ),
            }
        )
        plan = await run_phase(bridge, client, plan_messages, READ_TOOLS, plan_deadline(total), MAX_PLAN_ROUNDS)
        # Re-snapshot regular files after read-only planning so any stray bash output
        # during planning cannot falsely satisfy the worker delivery gate.
        try:
            before, _, before_trunc = await snapshot(bridge)
        except Cancelled:
            raise
        except Exception:
            pass

    planned_deliverables = gates.extract_planned_deliverables(plan, workdir=bridge.workdir) if plan else []
    worker_masker = ObservationMasker(keep_last=MASK_KEEP_LAST, polling=MASK_POLLING)

    await bridge.log("phase work")
    messages: list[dict] = [
        {"role": "system", "content": system_prompt(bridge.workdir)},
        {"role": "user", "content": bridge.instruction},
    ]
    if preview:
        messages.append({"role": "user", "content": "Project preview:\n" + preview})
    if plan:
        messages.append({"role": "user", "content": "Plan (revise it if the files disagree):\n" + plan})
    stop = WRAP_UP_SEC if total is not None else None
    summary = await run_phase(bridge, client, messages, WRITE_TOOLS, stop, MAX_WORKER_ROUNDS, masker=worker_masker)

    if not short:
        try:
            after, links_after, after_trunc = await snapshot(bridge)
            issues = gates.diff_issues(
                before,
                after,
                sorted(links_after - links_before),
                bridge.written,
                before_trunc or after_trunc,
                expected_paths=planned_deliverables or None,
                workdir=bridge.workdir,
            )
        except Cancelled:
            raise
        except Exception as exc:
            issues = []
            await bridge.log(f"gate skipped: {type(exc).__name__}")
        left = bridge.time_left()
        if issues and left is not None and left > FIX_MIN_SEC:
            await bridge.log("phase fix")
            fix_parts = ["Structural checks failed:\n- " + "\n- ".join(issues)]
            if ENABLE_STATE_CARD:
                fix_parts.append(
                    build_state_card(
                        written=bridge.written,
                        planned=planned_deliverables,
                        gate_issues=issues,
                        last_nonzero_bash=bridge.last_nonzero_bash,
                    )
                )
            fix_parts.append("Fix the files, then summarize.")
            messages.append({"role": "user", "content": "\n\n".join(fix_parts)})
            summary = await run_phase(bridge, client, messages, WRITE_TOOLS, WRAP_UP_SEC, 8, masker=worker_masker)

    await bridge.done(summary or bridge.final_message)


async def handler(ws: Any) -> None:
    raw = await ws.recv()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    try:
        task = json.loads(raw)
    except json.JSONDecodeError:
        await ws.send(json.dumps({"type": "error", "message": "first frame was not JSON"}))
        return
    if task.get("type") != "task":
        await ws.send(json.dumps({"type": "error", "message": "first frame was not task"}))
        return
    bridge = Bridge(ws, task)
    reader = asyncio.create_task(bridge.reader())
    try:
        await solve(bridge)
    except Cancelled:
        await bridge.done(bridge.final_message or "timed out; partial files may remain on disk")
    except Exception as exc:
        await bridge.error(f"{type(exc).__name__}: {exc}")
    finally:
        reader.cancel()
        if not bridge.finished:
            await bridge.done(bridge.final_message)


async def main() -> None:
    if websockets is None:
        raise RuntimeError("missing websockets; install requirements.txt")
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    print(f"[ple-plan-once] listening on ws://{host}:{port}", flush=True)
    async with websockets.serve(
        handler,
        host,
        port,
        max_size=16 * 1024 * 1024,
        ping_interval=None,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
