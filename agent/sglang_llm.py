"""Self-hosted generation backend: Qwen via SGLang /v1/chat/completions.

Same generate() interface as agent.bedrock_llm.BedrockLLM, so the two are
interchangeable in build_graph_v2(decision, llm). The SGLang server that
answers /v1/systemone decisions serves this endpoint from the same process
and the same model weights -- one serving architecture, two reasoning modes.

Marginal token cost of a self-hosted call is 0; the fixed GPU cost is
accounted for explicitly where it matters (notebook 10 cost report), not
hidden here.
"""

import json
import os
import time
import urllib.request

from .bedrock_llm import LLMResult


class SGLangLLM:
    name = "qwen3-vl-8b"

    def __init__(self, model: str = "Qwen/Qwen3-VL-8B-Instruct", port: int = 8001,
                 host: str | None = None, temperature: float = 0.3):
        # host 우선순위: 인자 > SGLANG_HOST > localhost (SGLangDecision과 동일)
        self.model = model
        host = host or os.environ.get("SGLANG_HOST", "localhost")
        self.url = f"http://{host}:{port}/v1/chat/completions"
        self.temperature = temperature

    def generate(self, *, system: str, user: str, max_tokens: int = 400,
                 thinking: bool = False) -> LLMResult:
        body = json.dumps({
            "model": self.model, "max_tokens": max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }, ensure_ascii=False).encode()
        req = urllib.request.Request(self.url, data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        resp = json.load(urllib.request.urlopen(req, timeout=300))
        ms = (time.perf_counter() - t0) * 1000.0
        text = resp["choices"][0]["message"]["content"] or ""
        u = resp.get("usage", {})
        usage = {"input_tokens": u.get("prompt_tokens", 0),
                 "output_tokens": u.get("completion_tokens", 0)}
        return LLMResult(text=text, latency_ms=round(ms, 2), usage=usage,
                         cost_usd=0.0)
