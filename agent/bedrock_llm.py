"""Thin Sonnet 5.5 wrapper for reasoning nodes (specialist summary, final respond)."""

import time
from dataclasses import dataclass


@dataclass
class LLMResult:
    text: str
    latency_ms: float
    usage: dict
    cost_usd: float
    # streaming runs only: when did the first text token arrive
    first_token_ms: float | None = None   # relative to this call's start
    first_token_at: float | None = None   # absolute time.perf_counter() timestamp


class BedrockLLM:
    def __init__(self, client, model_id: str, price: dict, name: str = "sonnet-5-5",
                 thinking: dict | None = None):
        self.client = client
        self.model_id = model_id
        self.price = price
        self.name = name
        # thinking config forwarded to every call. The workshop keeps thinking
        # off for short support replies: Sonnet 5.5 accepts
        # {"type": "between_tools"}; Haiku 5.5 accepts {"type": "disabled"}.
        self.thinking = thinking

    def generate(self, *, system: str, user: str, max_tokens: int = 400,
                 stream: bool = False, on_text=None) -> LLMResult:
        """One generation call. With stream=True the reply is streamed: on_text
        (if given) receives each text chunk as it arrives, and the result carries
        first-token timing — the number that matters for perceived latency."""
        t0 = time.perf_counter()
        first_at = None
        extra = {"thinking": self.thinking} if self.thinking else {}
        if stream:
            chunks = []
            with self.client.messages.stream(
                model=self.model_id, max_tokens=max_tokens,
                system=system, messages=[{"role": "user", "content": user}],
                **extra,
            ) as s:
                for piece in s.text_stream:
                    if first_at is None:
                        first_at = time.perf_counter()
                    chunks.append(piece)
                    if on_text:
                        on_text(piece)
                resp = s.get_final_message()
            text = "".join(chunks)
        else:
            resp = self.client.messages.create(
                model=self.model_id, max_tokens=max_tokens,
                system=system, messages=[{"role": "user", "content": user}],
                **extra,
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        ms = (time.perf_counter() - t0) * 1000.0
        usage = {"input_tokens": resp.usage.input_tokens,
                 "output_tokens": resp.usage.output_tokens}
        cost = (usage["input_tokens"] * self.price["input_per_mtok"]
                + usage["output_tokens"] * self.price["output_per_mtok"]) / 1e6
        return LLMResult(text=text, latency_ms=round(ms, 2), usage=usage,
                         cost_usd=round(cost, 8),
                         first_token_ms=round((first_at - t0) * 1000.0, 2) if first_at else None,
                         first_token_at=first_at)
