from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Optional

import msgspec
from fastapi import HTTPException

from sglang.srt.entrypoints.openai.chat_encoding import continues_final_assistant
from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
    ADAPTER_OUTPUT_PARSERS,
    OPENAI_CHAT_WIRE,
    select_new_output_ids,
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import FunctionResponse, ToolCall
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks
    from sglang.srt.entrypoints.openai.protocol import (
        ChatCompletionRequest,
        ResponsesRequest,
        Tool,
    )
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TEXT_PARSING_ERROR = (
    "Ergo reasoning and tool calls are framed by CONTROL token ids, which decoded "
    "text does not carry"
)


class ErgoChatEncodingAdapter:
    collects_openai_media = False
    history_tool_call_arguments = "strict"
    renders_response_format = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE
    native_encoder = None

    def __init__(
        self,
        *,
        tokenizer: ErgoTokenizer,
        reasoning_parser: Optional[str],
        tool_call_parser: Optional[str],
        chat_hooks: ChatOutputHooks,
    ):
        if (reasoning_parser, tool_call_parser) != ADAPTER_OUTPUT_PARSERS["ergo"]:
            raise ValueError(
                f"Ergo requires ergo parsers; got --reasoning-parser {reasoning_parser!r} "
                f"and --tool-call-parser {tool_call_parser!r}. Leave both unset."
            )
        self._tokenizer, self._hooks = tokenizer, chat_hooks

    @property
    def output(self) -> ErgoChatEncodingAdapter:
        return self

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        return None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        return encode_messages(
            messages,
            tokenizer=self._tokenizer,
            tools=tools,
            thinking=thinking,
            continue_final_message=request.continue_final_message,
        )

    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: dict[str, Any],
    ) -> tuple[Optional[str], str, Optional[list[ToolCall]], dict[str, Any]]:
        delta = self._new_chat_parser(request).finish(
            output_ids, finish_reason, keep_matched_stop=request.no_stop_trim
        )
        if not delta.tool_calls:
            return delta.reasoning or None, delta.content, None, finish_reason
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        calls = self._chat_tool_calls(delta.tool_calls, request)
        return delta.reasoning or None, delta.content, calls, finish_reason

    def stream_chat_chunks(
        self,
        *,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        parser_dict: dict[int, Any],
        has_tool_calls: dict[int, bool],
        choice_logprobs: Optional[dict],
        finish_reason_type: Optional[str],
        usage: Optional[dict[str, Any]],
    ) -> list[str]:
        parser = parser_dict.setdefault(index, self._new_chat_parser(request))
        new_ids = select_new_output_ids(
            output_ids=content["output_ids"],
            num_consumed_tokens=parser.num_consumed_tokens,
            completion_tokens=content["meta_info"]["completion_tokens"],
            finish_reason_type=finish_reason_type,
            incremental=get_serving().incremental_streaming_output,
        )
        delta = (
            parser.feed(new_ids)
            if finish_reason_type is None
            else parser.finish(
                new_ids,
                content["meta_info"]["finish_reason"],
                keep_matched_stop=request.no_stop_trim,
            )
        )
        if delta.tool_calls:
            has_tool_calls[index] = True
        chunks: list[str] = []
        base = dict(
            chunk_id=content["meta_info"]["id"],
            created=created,
            model=request.model,
            index=index,
            usage=usage,
        )
        items = delta.segments or ((("", ""),) if choice_logprobs is not None else ())
        for kind, value in items:
            calls = (
                self._chat_tool_calls((value,), request) if kind == "tool_call" else []
            )
            chunks.extend(
                token_output_sse_chunks(
                    **base,
                    logprobs=choice_logprobs,
                    reasoning=value if kind == "reasoning" else "",
                    content=value if kind == "content" else "",
                    tool_calls=calls,
                )
            )
            choice_logprobs = None
        return chunks

    def parse_responses_output(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        output_ids: list[int],
        finish_reason: Optional[dict[str, Any]],
        separate_reasoning: bool,
        parse_tool_calls: bool,
    ) -> tuple[str, str, list[ToolCallItem]]:
        delta = ErgoOutputParser(
            self._tokenizer,
            starts_in_reasoning=require_reasoning,
            parse_tool_calls=parse_tool_calls,
            separate_reasoning=separate_reasoning,
        ).finish(output_ids, finish_reason, keep_matched_stop=False)
        return delta.reasoning, delta.content, _tool_call_items(delta.tool_calls)

    def new_responses_stream(
        self,
        *,
        request: ResponsesRequest,
        require_reasoning: bool,
        separate_reasoning: bool,
        parse_tool_calls: bool,
    ) -> ErgoResponsesStream:
        return ErgoResponsesStream(
            ErgoOutputParser(
                self._tokenizer,
                starts_in_reasoning=require_reasoning,
                parse_tool_calls=parse_tool_calls,
                separate_reasoning=separate_reasoning,
                stop=_request_stops(request),
            )
        )

    def separate_reasoning_text(self, text: str) -> tuple[str, str]:
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    def parse_function_call_text(
        self, text: str, tools: list[Tool]
    ) -> tuple[str, list[ToolCallItem]]:
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    def _new_chat_parser(self, request: ChatCompletionRequest) -> ErgoOutputParser:
        last_role = request.messages[-1].role if request.messages else None
        cont = continues_final_assistant(
            last_role=last_role, continue_final_message=request.continue_final_message
        )
        return ErgoOutputParser(
            self._tokenizer,
            starts_in_reasoning=self._hooks.thinking_requested(request) and not cont,
            parse_tool_calls=self._hooks.tool_call_parsing_active(request),
            separate_reasoning=request.separate_reasoning,
            stop=_request_stops(request),
        )

    def _chat_tool_calls(
        self, calls: tuple[ErgoToolCall, ...], request: ChatCompletionRequest
    ) -> list[ToolCall]:
        hist = self._hooks.history_tool_calls_count(request)
        return [
            ToolCall(
                id=self._hooks.tool_call_id(
                    ToolCallItem(tool_index=c.index, name=c.name, parameters=""), hist
                ),
                index=c.index,
                function=FunctionResponse(name=c.name, arguments=c.arguments),
            )
            for c in calls
        ]


class ErgoResponsesStream:
    def __init__(self, parser: ErgoOutputParser):
        self._parser = parser
        self._incremental = get_serving().incremental_streaming_output

    def step(
        self, chunk: dict[str, Any], finish_reason: Optional[dict[str, Any]]
    ) -> tuple[str, str, list[ToolCallItem]]:
        new_ids = select_new_output_ids(
            output_ids=chunk.get("output_ids") or [],
            num_consumed_tokens=self._parser.num_consumed_tokens,
            completion_tokens=chunk["meta_info"]["completion_tokens"],
            finish_reason_type=finish_reason["type"] if finish_reason else None,
            incremental=self._incremental,
        )
        delta = (
            self._parser.feed(new_ids)
            if finish_reason is None
            else self._parser.finish(new_ids, finish_reason, keep_matched_stop=False)
        )
        return delta.reasoning, delta.content, _tool_call_items(delta.tool_calls)


def _request_stops(
    request: Optional[ChatCompletionRequest | ResponsesRequest],
) -> tuple[str, ...]:
    s = getattr(request, "stop", None)
    return (
        ((s,) if s else ()) if isinstance(s, str) else tuple(x for x in (s or ()) if x)
    )


def _tool_call_items(calls: tuple[ErgoToolCall, ...]) -> list[ToolCallItem]:
    return [
        ToolCallItem(tool_index=c.index, name=c.name, parameters=c.arguments)
        for c in calls
    ]


DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)

_ASSISTANT_LABEL = "Assistant"
_SPEAKER_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": _ASSISTANT_LABEL,
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}


def encode_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: ErgoTokenizer,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    thinking: bool = True,
    continue_final_message: bool = False,
) -> list[int]:
    p = tokenizer.control_protocol
    if p is None:
        raise ValueError(
            "Ergo tokenizer has no CONTROL pieces; serves /generate and /v1/completions only."
        )
    ordered = _order_tool_results([dict(m) for m in messages])
    if not any(m["role"] in ("system", "developer") for m in messages):
        ordered.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    cont = continues_final_assistant(
        last_role=ordered[-1]["role"], continue_final_message=continue_final_message
    )
    out: list[int] = []
    pending_tools = list(tools or [])
    for idx, msg in enumerate(ordered):
        role = msg["role"]
        if role not in _SPEAKER_LABELS:
            raise ValueError(f"Unsupported Ergo chat role: {role!r}")
        if out:
            out += tokenizer.encode("\n")
        out += [*tokenizer.encode(_SPEAKER_LABELS[role]), p.open_id]
        if role == "assistant":
            out += _encode_assistant_body(msg, tokenizer)
        else:
            text = _content_to_text(msg.get("content"), role=role)
            if role in ("system", "developer") and pending_tools:
                # Concatenate before tokenizing so trailing "\n" merges as in training.
                text += _format_tool_definitions(pending_tools)
                pending_tools = []
            out += tokenizer.encode(text)
        if not (cont and idx == len(ordered) - 1):
            out.append(p.close_id)
    if not cont:
        out += [
            *tokenizer.encode("\n" + _ASSISTANT_LABEL),
            p.open_id,
            p.reasoning_open_id,
        ]
        if not thinking:
            out.append(p.reasoning_close_id)
    return out


def _order_tool_results(messages: list[dict]) -> list[dict]:
    # CONTROL framing pairs results by position, so every run must cover all calls.
    ordered: list[dict] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg["role"] in ("tool", "function"):
            raise ValueError("Ergo tool results must follow assistant tool calls")
        ordered.append(msg)
        i += 1
        if msg["role"] != "assistant" or not msg.get("tool_calls"):
            continue
        calls, start = msg["tool_calls"], i
        while i < len(messages) and messages[i]["role"] in ("tool", "function"):
            i += 1
        results = messages[start:i]
        if not results and i == len(messages):
            continue
        if len(results) != len(calls):
            raise ValueError(
                f"Ergo tool-result run requires {len(calls)} results; got {len(results)}"
            )
        rids = [r.get("tool_call_id") for r in results]
        if all(cid is None for cid in rids):
            ordered.extend(results)
            continue
        if any(cid is None for cid in rids):
            raise ValueError(
                "Ergo tool-result run must provide or omit tool_call_id on all results"
            )
        cids = [c.get("id") for c in calls]
        if None in cids or len(set(cids)) != len(cids):
            raise ValueError("Ergo assistant tool calls must have unique ids")
        if len(set(rids)) != len(rids):
            raise ValueError("Ergo tool-result run contains duplicate tool_call_id")
        if set(rids) != set(cids):
            raise ValueError(
                f"Ergo tool_call_id mismatch: expected {cids!r}, got {rids!r}"
            )
        by_id = dict(zip(rids, results))
        ordered.extend(by_id[cid] for cid in cids)
    return ordered


def _encode_assistant_body(msg: Mapping[str, Any], tok: ErgoTokenizer) -> list[int]:
    p = tok.control_protocol
    r = _content_to_text(msg.get("reasoning_content"), role="assistant reasoning")
    c = _content_to_text(msg.get("content"), role="assistant")
    out = [p.reasoning_open_id, *tok.encode(r), p.reasoning_close_id, *tok.encode(c)]
    for call in msg.get("tool_calls") or []:
        payload = json.dumps(
            _tool_call_payload(call), ensure_ascii=False, separators=(",", ":")
        )
        out += [p.function_open_id, *tok.encode(payload), p.function_close_id]
    return out


def _content_to_text(content: Any, *, role: str) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise ValueError(f"Ergo {role} content must be a string or a list of parts")
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif part.get("type") == "text":
            parts.append(part["text"])
        else:
            raise ValueError(
                f"Ergo {role} supports text parts only, got {part.get('type')!r}"
            )
    return "".join(parts)


def _tool_call_payload(call: Mapping[str, Any]) -> dict[str, Any]:
    function = call["function"]
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Ergo assistant tool call arguments must be a JSON object")
    return {"name": function["name"], "arguments": arguments}


def _format_tool_definitions(tools: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        [_tool_definition(t) for t in tools], ensure_ascii=False, separators=(",", ":")
    )
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


def _tool_definition(tool: Mapping[str, Any]) -> dict[str, Any]:
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump()
    if not isinstance(tool, Mapping):
        raise ValueError("Ergo tool definitions must be objects")
    fn = tool.get("function") or {}
    name, desc, params = (
        fn.get("name"),
        fn.get("description") or "",
        fn.get("parameters"),
    )
    params = {} if params is None else params
    if not isinstance(params, dict):
        raise ValueError(f"tool {name!r}: parameters must be a JSON object")
    params = dict(params)
    if "type" not in params:
        params = {"type": "object", **params}
    if "properties" not in params:
        items = list(params.items())
        at = list(params).index("type") + 1
        params = dict([*items[:at], ("properties", {}), *items[at:]])
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params},
    }


# Preceding tokens kept so SentencePiece preserves word-boundary spaces.
_DECODE_CONTEXT_TOKENS = 5


class ErgoToolCall(msgspec.Struct, frozen=True):
    index: int
    name: str
    arguments: str


class ErgoOutputDelta(msgspec.Struct, frozen=True):
    reasoning: str = ""
    content: str = ""
    tool_calls: tuple[ErgoToolCall, ...] = ()
    segments: tuple[tuple[str, str | ErgoToolCall], ...] = ()


class ErgoOutputParser:
    def __init__(
        self,
        tokenizer: ErgoTokenizer,
        *,
        starts_in_reasoning: bool,
        parse_tool_calls: bool,
        separate_reasoning: bool = True,
        stop: Sequence[str] = (),
    ):
        self._tokenizer = tokenizer
        p = self._protocol = tokenizer.control_protocol
        self._end_ids = (p.close_id, tokenizer.eos_token_id)
        self._control_ids = {
            *self._end_ids,
            p.open_id,
            p.reasoning_open_id,
            p.reasoning_close_id,
            p.function_open_id,
            p.function_close_id,
        } | getattr(tokenizer, "control_token_ids", frozenset())
        self._parse_tool_calls = parse_tool_calls
        self._separate_reasoning = separate_reasoning
        self._in_reasoning, self._payload_ids = starts_in_reasoning, None
        self._num_tool_calls, self._ended, self.num_consumed_tokens = 0, False, 0
        self._decode_context_ids, self._undecoded_ids, self._pending_ids = [], [], []
        self._stop_hold_chars = max(0, max((len(s) for s in stop), default=0) - 1)

    def feed(self, token_ids: Sequence[int], *, final: bool = False) -> ErgoOutputDelta:
        if final:
            return self.finish(token_ids)
        self.num_consumed_tokens += len(token_ids)
        if self._ended:
            return ErgoOutputDelta()
        self._pending_ids.extend(token_ids)
        ready = self._release_pending_ids()
        if not ready:
            return ErgoOutputDelta()
        segments: list[tuple[str, str | ErgoToolCall]] = []
        self._consume_ids(ready, segments)
        if self._ended:
            self._finish(segments)
        return _build_delta(segments)

    def _decode_suffix(self, prefix: list[int], suffix: Sequence[int]) -> str:
        ctx = prefix[-_DECODE_CONTEXT_TOKENS:]
        return self._tokenizer.decode([*ctx, *suffix])[
            len(self._tokenizer.decode(ctx)) :
        ]

    def finish(
        self,
        token_ids: Sequence[int] = (),
        finish_reason: Optional[Mapping[str, Any]] = None,
        *,
        keep_matched_stop: bool = False,
    ) -> ErgoOutputDelta:
        self.num_consumed_tokens += len(token_ids)
        if self._ended:
            return ErgoOutputDelta()
        all_ids, self._pending_ids = self._pending_ids + list(token_ids), []
        matched = (finish_reason or {}).get("matched")
        if (
            isinstance(matched, int)
            and not keep_matched_stop
            and all_ids
            and all_ids[-1] == matched
            and matched not in self._control_ids
        ):
            all_ids = all_ids[:-1]
        is_str_stop = isinstance(matched, str) and bool(matched) and bool(all_ids)
        last_len = (
            len(
                self._decode_suffix(
                    self._decode_context_ids + self._undecoded_ids + all_ids[:-1],
                    all_ids[-1:],
                )
            )
            if is_str_stop
            else 0
        )
        segments: list[tuple[str, str | ErgoToolCall]] = []
        self._consume_ids(all_ids, segments)
        self._finish(segments)
        if is_str_stop and segments and segments[-1][0] in ("reasoning", "content"):
            kind, text = segments[-1]
            cut = text.find(matched, max(0, len(text) - (last_len + len(matched) - 1)))
            if cut != -1:
                cut += len(matched) if keep_matched_stop else 0
                segments[-1:] = [(kind, text[:cut])] if cut else []
        return _build_delta(segments)

    def _release_pending_ids(self) -> list[int]:
        if not self._stop_hold_chars:
            ready, self._pending_ids = self._pending_ids, []
            return ready
        held, base = (
            len(self._pending_ids),
            self._decode_context_ids + self._undecoded_ids,
        )
        while held > 0:
            if (
                len(
                    self._decode_suffix(
                        base + self._pending_ids[:held], self._pending_ids[held:]
                    )
                )
                >= self._stop_hold_chars
            ):
                break
            held -= 1
        ready, self._pending_ids = self._pending_ids[:held], self._pending_ids[held:]
        return ready

    def _append_text(
        self, segments: list[tuple[str, str | ErgoToolCall]], kind: str, text: str
    ) -> None:
        if not text:
            return
        if kind == "reasoning" and not self._separate_reasoning:
            kind = "content"
        if segments and segments[-1][0] == kind:
            segments[-1] = (kind, segments[-1][1] + text)
        else:
            segments.append((kind, text))

    def _consume_ids(
        self, token_ids: Sequence[int], segments: list[tuple[str, str | ErgoToolCall]]
    ) -> None:
        p = self._protocol
        for tid in token_ids:
            if self._ended:
                break
            if tid in self._end_ids:
                self._ended = True
            elif self._in_reasoning:
                if tid == p.reasoning_close_id:
                    self._append_text(segments, "reasoning", self._flush_text())
                    self._in_reasoning = False
                elif tid != p.reasoning_open_id:
                    self._append_text(segments, "reasoning", self._decode_text([tid]))
            elif self._payload_ids is not None:
                if tid != p.function_close_id:
                    self._payload_ids.append(tid)
                else:
                    payload, self._payload_ids = (
                        self._tokenizer.decode(self._payload_ids),
                        None,
                    )
                    call = self._parse_tool_call(payload)
                    if call is None:
                        self._append_text(segments, "content", payload)
                    else:
                        segments.append(("tool_call", call))
                        self._num_tool_calls += 1
            elif tid in (p.reasoning_open_id, p.function_open_id):
                self._append_text(segments, "content", self._flush_text())
                if tid == p.reasoning_open_id:
                    self._in_reasoning = True
                else:
                    self._payload_ids = []
            elif tid != p.function_close_id:
                self._append_text(segments, "content", self._decode_text([tid]))

    def _parse_tool_call(self, payload: str) -> Optional[ErgoToolCall]:
        if not self._parse_tool_calls:
            return None
        try:
            val = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if not (
            isinstance(val, dict)
            and isinstance(val.get("name"), str)
            and isinstance(val.get("arguments"), dict)
        ):
            return None
        return ErgoToolCall(
            index=self._num_tool_calls,
            name=val["name"],
            arguments=json.dumps(val["arguments"], ensure_ascii=False),
        )

    def _finish(self, segments: list[tuple[str, str | ErgoToolCall]]) -> None:
        kind = "reasoning" if self._in_reasoning else "content"
        self._append_text(segments, kind, self._flush_text())
        if self._payload_ids is not None:
            self._append_text(
                segments, "content", self._tokenizer.decode(self._payload_ids)
            )
            self._payload_ids = None
        self._ended = True

    def _decode_text(self, token_ids: Sequence[int]) -> str:
        self._undecoded_ids += token_ids
        out = self._decode_suffix(self._decode_context_ids, self._undecoded_ids)
        # Hold incomplete multi-byte characters (U+FFFD) until the final byte arrives.
        if out.endswith("\ufffd"):
            return ""
        self._decode_context_ids = (self._decode_context_ids + self._undecoded_ids)[
            -_DECODE_CONTEXT_TOKENS:
        ]
        self._undecoded_ids = []
        return out

    def _flush_text(self) -> str:
        out = self._decode_suffix(self._decode_context_ids, self._undecoded_ids)
        self._decode_context_ids, self._undecoded_ids = [], []
        return out


def _build_delta(
    segments: list[tuple[str, str | ErgoToolCall]],
) -> ErgoOutputDelta:
    return ErgoOutputDelta(
        reasoning="".join(v for k, v in segments if k == "reasoning"),
        content="".join(v for k, v in segments if k == "content"),
        tool_calls=tuple(v for k, v in segments if k == "tool_call"),
        segments=tuple(segments),
    )
