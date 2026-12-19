"""Chat model behind an API, configured by <PROVIDER>_* variables in .env.

<PROVIDER>_API_KEY, <PROVIDER>_API_BASE   key and base URL (required)
<PROVIDER>_SDK                           "anthropic" or "openai" (default: anthropic for api.anthropic.com)
<PROVIDER>_THINKING=1                    keep thinking on (default: off)
<PROVIDER>_EFFORT, <PROVIDER>_TIMEOUT    Claude effort level, request timeout in seconds
"""
import os
import threading
import time

import anthropic
import openai
from dotenv import load_dotenv
from openai import OpenAI

from prompts.prompt_uni import BASE_SYSTEM_PROMPT

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"))

_CLAUDE_THINKING_OFF = {}
_CLAUDE_THINKING_LOCK = threading.Lock()


def claude_thinking_off(client, model):
    """Return the `thinking` value that turns thinking off (or lowest) for `model`, or None if it can't be."""
    with _CLAUDE_THINKING_LOCK:
        if model not in _CLAUDE_THINKING_OFF:
            types = {}
            try:
                caps = client.models.retrieve(model).model_dump().get("capabilities") or {}
                types = (caps.get("thinking") or {}).get("types") or {}
            except anthropic.AnthropicError as e:
                print("note: Models API lookup for %s failed (%s); sending no thinking setting" % (model, e))
            if (types.get("disabled") or {}).get("supported"):
                value = {"type": "disabled"}
            elif (types.get("between_tools") or {}).get("supported"):
                value = {"type": "between_tools"}
            else:
                value = None
            _CLAUDE_THINKING_OFF[model] = value
            print("%s: thinking setting %s" % (model, value or "not sent (thinking can't be turned off)"))
        return _CLAUDE_THINKING_OFF[model]


class APIModel:
    API_ERROR_OUTPUT = "$ERROR$"
    API_RETRY_SLEEP = 20

    def __init__(self, model_name, provider="CLAUDE", system_prompt=BASE_SYSTEM_PROMPT):
        self.model_name = model_name
        self.provider = p = provider.upper()
        self.system_prompt = system_prompt
        self.max_retry = int(os.getenv("API_MAX_RETRY", "10"))
        base_url = os.getenv(p + "_API_BASE")
        api_key = os.getenv(p + "_API_KEY") or "EMPTY"
        timeout = float(os.getenv(p + "_TIMEOUT", "180"))
        self.is_claude = "anthropic.com" in (base_url or "")
        self.use_anthropic_sdk = os.getenv(p + "_SDK", "anthropic" if self.is_claude else "openai").lower() == "anthropic"
        if self.use_anthropic_sdk:
            base = (base_url or "").rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
            self.client = anthropic.Anthropic(api_key=api_key, base_url=base or None, timeout=timeout, max_retries=0)
        else:
            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)

        if os.getenv(p + "_THINKING", "0") == "1":
            self.extra_body = None
        elif self.is_claude or self.use_anthropic_sdk:
            self.extra_body = {"thinking": {"type": "disabled"}}
        else:
            self.extra_body = {"enable_thinking": False,
                               "thinking": {"type": "disabled"},
                               "chat_template_kwargs": {"enable_thinking": False}}

        self.last_reasoning = None
        self.last_usage = None
        self.last_finish_reason = None
        self.last_error = None

    def __call__(self, conv, histories=None, max_new_tokens=4096, temperature=1e-8, top_p=1.0, cache_prefix=None):
        """Answer `conv` after the earlier (question, answer) turns; returns (answer, turns including this one)."""
        histories = list(histories or [])
        if self.use_anthropic_sdk:
            answer = self._generate_anthropic(conv, histories, max_new_tokens, cache_prefix)
        else:
            answer = self._generate_openai(conv, histories, max_new_tokens, temperature, top_p)
        return answer, histories + [(conv, answer)]

    def _failed(self, e):
        self.last_error = "%s: %s" % (type(e).__name__, e)
        print("%s:" % type(e).__name__, e)
        time.sleep(self.API_RETRY_SLEEP)

    def _generate_openai(self, conv, histories, max_n_tokens, temperature, top_p):
        messages = [{"role": "system", "content": self.system_prompt}]
        for history_conv, history_ans in histories:
            messages.append({"role": "user", "content": history_conv})
            messages.append({"role": "assistant", "content": history_ans})
        messages.append({"role": "user", "content": conv})
        sampling = {} if self.is_claude else dict(temperature=max(float(temperature), 1e-2), top_p=top_p)

        self.last_error = None
        for _ in range(self.max_retry):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, extra_body=self.extra_body,
                    max_tokens=max_n_tokens, **sampling)
            except openai.OpenAIError as e:
                self._failed(e)
                continue
            choice = response.choices[0]
            msg = choice.message
            self.last_reasoning = getattr(msg, "reasoning_content", None)
            if self.last_reasoning is None:
                extra = getattr(msg, "model_extra", None) or {}
                self.last_reasoning = extra.get("reasoning_content") or extra.get("reasoning")
            self.last_finish_reason = getattr(choice, "finish_reason", None)
            usage = getattr(response, "usage", None)
            self.last_usage = usage.model_dump() if hasattr(usage, "model_dump") else usage
            return msg.content or ""
        return self.API_ERROR_OUTPUT

    def _generate_anthropic(self, conv, histories, max_n_tokens, cache_prefix):
        def user_blocks(text):
            if cache_prefix and text.startswith(cache_prefix) and len(text) > len(cache_prefix):
                return [{"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": text[len(cache_prefix):]}]
            return [{"type": "text", "text": text}]

        messages = []
        for history_conv, history_ans in histories:
            messages.append({"role": "user", "content": user_blocks(history_conv)})
            messages.append({"role": "assistant", "content": history_ans})
        messages.append({"role": "user", "content": user_blocks(conv)})

        kwargs = dict(model=self.model_name, max_tokens=max_n_tokens, system=self.system_prompt, messages=messages)
        effort = os.getenv(self.provider + "_EFFORT")
        if self.extra_body:
            thinking = claude_thinking_off(self.client, self.model_name)
            if thinking:
                kwargs["thinking"] = thinking
            elif not effort:
                effort = "low"
        if effort:
            kwargs["extra_body"] = {"output_config": {"effort": effort}}

        self.last_error = None
        for _ in range(self.max_retry):
            try:
                response = self.client.messages.create(**kwargs)
            except anthropic.AnthropicError as e:
                self._failed(e)
                continue
            self.last_reasoning = "".join(
                getattr(b, "thinking", "") or "" for b in response.content if b.type == "thinking") or None
            self.last_finish_reason = response.stop_reason
            self.last_usage = response.usage.model_dump()
            return "".join(b.text for b in response.content if b.type == "text")
        return self.API_ERROR_OUTPUT
