from typing import Any, Dict
import os
import streamlit as st

# This module provides a factory to get an LLM-like object.
# The returned object follows a tiny interface: it must implement a `generate(prompt: str) -> str` method.
# We provide a thin wrapper around OpenAI for now. Swap implementation to use other providers later.

from typing import Any, Dict
import os
from openai import OpenAI

# This module provides a factory to get an LLM-like object.
# The returned object follows a tiny interface: it must implement a `generate(prompt: str) -> str` method.
# We provide a thin wrapper around OpenAI for now and a MockLLM for offline testing.


class BaseLLM:
    """Minimal LLM interface to keep things replaceable.

    Implementations should subclass this and provide `generate(prompt)`.
    """

    def generate(self, prompt: str) -> str:
        raise NotImplementedError()


class MockLLM(BaseLLM):
    """A simple mock LLM that echoes or returns a canned response.

    Useful for development and tests without network calls.
    """

    def __init__(self, reply: str = None):
        self.reply = reply

    def generate(self, prompt: str) -> str:
        if self.reply is not None:
            return self.reply
        # default: echo a short summary
        snippet = prompt.strip()
        if len(snippet) > 200:
            snippet = snippet[:197] + "..."
        return f"[Mock reply] I received your prompt: {snippet}"


class OpenAILLM(BaseLLM):
    def __init__(self, model: str = "gpt-4", **kwargs):
        # import lazily so module import doesn't fail when openai isn't installed

        self.openai = OpenAI(base_url="https://chat.expertcity.com/api",api_key=st.secrets["OPENAI_API_KEY"],)

        self.model = model
        self.kwargs = kwargs or {}

    def generate(self, prompt: str) -> str:

        resp = self.openai.chat.completions.create(model="gpt-4o", 
            messages=[{"role": "user", "content": prompt}],
            **self.kwargs,
        )
        # extract assistant content
        choices = getattr(resp, "choices", None) or resp.get("choices", [])
        if choices:
            first = choices[0]
            # support both object and dict shapes
            if hasattr(first, "message"):
                return first.message.get("content") if isinstance(first.message, dict) else first.message.content
            return first.get("message", {}).get("content", "")
        return ""


def get_llm(provider: str = "openai", **kwargs) -> BaseLLM:
    """Factory to obtain an LLM object.

    provider: 'openai' (default), 'mock', or other provider id you may implement later.
    kwargs: forwarded to the implementation's constructor (e.g., model='gpt-4')
    """
    provider = (provider or "").lower()
    if provider == "openai":
        return OpenAILLM(**kwargs)
    if provider == "mock":
        return MockLLM(**kwargs)
    # add other providers here
    raise ValueError(f"Unknown LLM provider: {provider}")
