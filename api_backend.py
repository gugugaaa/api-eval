"""Adapters for generation APIs and the typed JEV Decisions API."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import re
from urllib.parse import urlsplit

import httpx
from openai import AsyncOpenAI


GENERATION_API_TYPES = ("responses", "completions", "gemini")
API_TYPES = (*GENERATION_API_TYPES, "jev")


def api_type_value(value: str | None) -> str:
    value = (value or "responses").strip().lower()
    if value == "response":
        value = "responses"
    if value not in API_TYPES:
        raise ValueError(f"Unknown API_TYPE {value!r}; choose {', '.join(API_TYPES)}.")
    return value


def validate_connection(base_url: str | None, api_key: str | None, model: str | None) -> None:
    if not base_url or not api_key or not model:
        raise ValueError("Set BASE_URL, API_KEY, and MODEL in .env or pass command-line options.")
    url = urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
        raise ValueError("BASE_URL must be an HTTP(S) API base address without query or fragment.")


def gemini_http_options(base_url: str, timeout: float) -> dict:
    # The SDK appends api_version itself. Preserve proxy prefixes, without doubling /v1beta.
    base_url = base_url.rstrip("/")
    version = re.search(r"/(v\d+(?:(?:beta|alpha)\d*)?)$", base_url)
    return {
        "base_url": base_url[:version.start()] if version else base_url,
        "api_version": version.group(1) if version else "v1beta",
        "timeout": max(1, int(timeout * 1000)),  # Gemini uses milliseconds; OpenAI uses seconds.
        "retry_options": {"attempts": 1},
    }


def field(obj, name: str, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def enum_value(value) -> str | None:
    return getattr(value, "value", value)


@dataclass
class APIResult:
    output_text: str = ""
    status: str | None = None
    finish_reason: str | None = None
    error: object = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    reasoning_items: int = 0
    reasoning_content_exposed: bool = False


def normalize_responses(response) -> APIResult:
    usage = field(response, "usage")
    details = field(usage, "output_tokens_details")
    output = field(response, "output", []) or []
    reasoning = [item for item in output if field(item, "type") == "reasoning"]
    text = field(response, "output_text") or "\n".join(
        field(part, "text", "")
        for item in output for part in (field(item, "content", []) or [])
        if field(part, "type") == "output_text"
    )
    return APIResult(
        output_text=text, status=field(response, "status"), error=field(response, "error"),
        finish_reason=field(field(response, "incomplete_details"), "reason"),
        input_tokens=field(usage, "input_tokens"),
        cached_input_tokens=field(field(usage, "input_tokens_details"), "cached_tokens"),
        output_tokens=field(usage, "output_tokens"), total_tokens=field(usage, "total_tokens"),
        reasoning_tokens=field(details, "reasoning_tokens"), reasoning_items=len(reasoning),
        reasoning_content_exposed=any(field(item, "summary") or field(item, "content") for item in reasoning),
    )


def normalize_completions(response) -> APIResult:
    choices = field(response, "choices", []) or []
    if not choices:
        raise RuntimeError("Chat Completions response has no choices.")
    choice = choices[0]
    message = field(choice, "message")
    content = field(message, "content") or ""
    if isinstance(content, list):
        content = "".join(field(part, "text", "") for part in content if field(part, "type") == "text")
    reasoning = field(message, "reasoning_content") or field(message, "reasoning")
    finish = enum_value(field(choice, "finish_reason"))
    usage = field(response, "usage")
    return APIResult(
        output_text=content, status="completed" if finish == "stop" else "incomplete", finish_reason=finish,
        input_tokens=field(usage, "prompt_tokens"),
        cached_input_tokens=field(field(usage, "prompt_tokens_details"), "cached_tokens"),
        output_tokens=field(usage, "completion_tokens"), total_tokens=field(usage, "total_tokens"),
        reasoning_tokens=field(field(usage, "completion_tokens_details"), "reasoning_tokens"),
        reasoning_items=int(bool(reasoning)), reasoning_content_exposed=bool(reasoning),
    )


def normalize_gemini(response) -> APIResult:
    candidates = field(response, "candidates", []) or []
    feedback = field(response, "prompt_feedback")
    blocked = enum_value(field(feedback, "block_reason"))
    if blocked in ("BLOCKED_REASON_UNSPECIFIED", "BLOCK_REASON_UNSPECIFIED", "UNSPECIFIED"):
        blocked = None
    if not candidates and not blocked:
        raise RuntimeError("Gemini response has no candidates or prompt block reason.")
    candidate = candidates[0] if candidates else None
    parts = field(field(candidate, "content"), "parts", []) or []
    thoughts = [part for part in parts if field(part, "thought", False)]
    finish = enum_value(field(candidate, "finish_reason")) or blocked
    usage = field(response, "usage_metadata")
    answer_tokens = field(usage, "candidates_token_count")
    thought_tokens = field(usage, "thoughts_token_count")
    return APIResult(
        output_text="".join(field(part, "text") for part in parts
                              if field(part, "text") and not field(part, "thought", False)),
        status="completed" if finish == "STOP" and not blocked else "incomplete", finish_reason=finish,
        input_tokens=field(usage, "prompt_token_count"),
        cached_input_tokens=field(usage, "cached_content_token_count"),
        output_tokens=answer_tokens + (thought_tokens or 0) if answer_tokens is not None else None,
        total_tokens=field(usage, "total_token_count"), reasoning_tokens=thought_tokens,
        reasoning_items=len(thoughts), reasoning_content_exposed=any(field(part, "text") for part in thoughts),
    )


def usage_values(response) -> tuple[int | None, int | None, int | None, int | None]:
    result = response if isinstance(response, APIResult) else normalize_responses(response)
    return result.input_tokens, result.cached_input_tokens, result.output_tokens, result.total_tokens


def reasoning_status(response) -> dict:
    result = response if isinstance(response, APIResult) else normalize_responses(response)
    return {
        "reasoning_tokens": result.reasoning_tokens, "reasoning_items": result.reasoning_items,
        "reasoning_content_exposed": result.reasoning_content_exposed,
        "thinking_disabled_confirmed": result.reasoning_tokens == 0 and not result.reasoning_items
                                       and not result.reasoning_content_exposed,
    }


def output_text(response) -> str:
    return response.output_text if isinstance(response, APIResult) else normalize_responses(response).output_text


def chat_messages(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                kind = part["type"]
                if kind == "input_text":
                    parts.append({"type": "text", "text": part["text"]})
                elif kind == "input_image":
                    parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
                elif kind == "input_audio":
                    parts.append({"type": "input_audio", "input_audio": part["input_audio"]})
                else:
                    raise ValueError(f"Unsupported input content type: {kind}")
            content = parts
        converted.append({"role": message["role"], "content": content})
    return converted


def gemini_contents(messages: list[dict]) -> tuple[list[dict], str | None]:
    contents, instructions = [], []
    for message in messages:
        content = message["content"]
        if message["role"] == "system":
            instructions.append(content if isinstance(content, str) else "\n".join(part["text"] for part in content))
            continue
        parts = []
        for part in ([{"type": "input_text", "text": content}] if isinstance(content, str) else content):
            kind = part["type"]
            if kind == "input_text":
                parts.append({"text": part["text"]})
            elif kind == "input_audio":
                audio = part["input_audio"]
                mime = {"wav": "audio/wav", "mp3": "audio/mpeg"}[audio["format"]]
                parts.append({"inline_data": {"mime_type": mime, "data": base64.b64decode(audio["data"], validate=True)}})
            elif kind == "input_image":
                header, data = part["image_url"].split(",", 1)
                if not header.startswith("data:image/") or not header.endswith(";base64"):
                    raise ValueError("Gemini image input must be a base64 image data URL.")
                parts.append({"inline_data": {"mime_type": header[5:-7], "data": base64.b64decode(data, validate=True)}})
            else:
                raise ValueError(f"Unsupported input content type: {kind}")
        contents.append({"role": "model" if message["role"] == "assistant" else "user", "parts": parts})
    return contents, "\n".join(instructions) or None


def gemini_thinking_config(model: str) -> dict | None:
    name = model.rsplit("/", 1)[-1].lower()
    if name.startswith("gemini-2.5-flash"):
        return {"thinking_budget": 0, "include_thoughts": False}
    # Gemini 3 cannot disable thinking; choose its lowest supported level.
    if name.startswith("gemini-3"):
        return {"thinking_level": "MINIMAL" if "flash" in name else "LOW", "include_thoughts": False}
    # Unknown aliases and other models retain their server defaults.
    return None


class APIBackend:
    def __init__(self, *, api_type: str, base_url: str, api_key: str, timeout: float):
        self.api_type = api_type_value(api_type)
        self.base_url, self.api_key, self.timeout = base_url, api_key, timeout

    async def __aenter__(self):
        if self.api_type == "jev":
            self.context = httpx.AsyncClient(
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                timeout=self.timeout,
            )
        elif self.api_type == "gemini":
            from google import genai

            self.context = genai.Client(
                vertexai=False, api_key=self.api_key,
                http_options=gemini_http_options(self.base_url, self.timeout),
            ).aio
        else:
            self.context = AsyncOpenAI(
                api_key=self.api_key, base_url=self.base_url.rstrip("/"), max_retries=0, timeout=self.timeout,
            )
        self.client = await self.context.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.context.__aexit__(*args)

    async def create(self, *, model: str, input: list[dict], temperature: float,
                     top_p: float, max_output_tokens: int) -> APIResult:
        if self.api_type == "jev":
            raise ValueError("JEV requires state/questions; use decide() or api_esconv_jev.py.")
        if self.api_type == "responses":
            response = await self.client.responses.create(
                model=model, input=input, temperature=temperature, top_p=top_p,
                max_output_tokens=max_output_tokens, reasoning={"effort": "none"},
            )
            return normalize_responses(response)
        if self.api_type == "completions":
            response = await self.client.chat.completions.create(
                model=model, messages=chat_messages(input), temperature=temperature, top_p=top_p,
                max_completion_tokens=max_output_tokens, reasoning_effort="none",
            )
            return normalize_completions(response)
        contents, system = gemini_contents(input)
        config = {"temperature": temperature, "top_p": top_p, "max_output_tokens": max_output_tokens}
        if system:
            config["system_instruction"] = system
        thinking = gemini_thinking_config(model)
        if thinking:
            config["thinking_config"] = thinking
        response = await self.client.models.generate_content(model=model, contents=contents, config=config)
        return normalize_gemini(response)

    async def decide(self, *, model: str, state: list, questions: dict) -> dict:
        """Send the typed payload unchanged; the caller validates its answer schema."""
        if self.api_type != "jev":
            raise ValueError("decide() requires API_TYPE=jev.")
        url = self.base_url.rstrip("/")
        if not url.endswith("/decisions"):
            url += "/decisions"
        response = await self.client.post(url, json={"model": model, "state": state, "questions": questions})
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or result.get("error") or not isinstance(result.get("answers"), dict):
            raise ValueError("Decisions response must contain answers and no error.")
        if set(result["answers"]) != set(questions):
            raise ValueError("Decisions response questions do not match the request.")
        return result
