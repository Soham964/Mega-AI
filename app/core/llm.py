"""
LLM client wrapper. Handles streaming, token counting, and structured outputs.
"""
import json
import logging
import os
import time
from typing import Any, AsyncGenerator, Optional

import anthropic

logger = logging.getLogger(__name__)

_client: Optional[anthropic.AsyncAnthropic] = None


def get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")


async def complete(
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 800,
    temperature: float = 0.3,
    json_mode: bool = False,
) -> tuple[str, int]:
    """
    Non-streaming completion. Returns (text, input_tokens).
    """
    client = get_client()
    if json_mode:
        system = system + "\n\nYou MUST respond with valid JSON only. No markdown fences, no preamble."

    t0 = time.time()
    response = await client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        temperature=temperature,
    )
    latency = (time.time() - t0) * 1000
    text = response.content[0].text if response.content else ""
    input_tokens = response.usage.input_tokens
    logger.debug(f"LLM call: {input_tokens} in / {response.usage.output_tokens} out / {latency:.0f}ms")
    return text, input_tokens


async def stream_complete(
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 800,
    temperature: float = 0.3,
) -> AsyncGenerator[str, None]:
    """
    Streaming completion. Yields text chunks.
    """
    client = get_client()
    async with client.messages.stream(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        temperature=temperature,
    ) as stream:
        async for text in stream.text_stream:
            yield text


async def complete_json(
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 800,
    schema_hint: str = "",
) -> Any:
    """
    Completion that expects and parses JSON output.
    """
    if schema_hint:
        system = system + f"\n\nExpected JSON schema:\n{schema_hint}"

    text, _ = await complete(system, messages, max_tokens, json_mode=True)

    # Strip markdown fences if present
    clean = text.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        clean = "\n".join(lines[1:-1]) if len(lines) > 2 else clean

    try:
        return json.loads(clean)
    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error: {e}\nRaw: {text[:500]}")
        raise ValueError(f"LLM returned invalid JSON: {e}") from e
