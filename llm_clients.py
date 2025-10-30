import time
from typing import Optional

from openai import OpenAI


class OpenAIClient:
    def __init__(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        top_p: float,
        timeout_s: int,
        max_retries: int,
        system_prompt: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        if timeout_s:
            client_kwargs["timeout"] = timeout_s

        self.client = OpenAI(**client_kwargs)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.max_retries = max_retries
        self.system_prompt = system_prompt or ""

    def chat(self, prompt: str, stream: bool = False) -> str:
        """
        Execute a chat completion request with optional streaming support.
        """
        attempt = 0
        backoff = 1.0
        last_error: Optional[Exception] = None

        while attempt <= self.max_retries:
            try:
                messages = []
                if self.system_prompt:
                    messages.append({"role": "system", "content": self.system_prompt})
                messages.append({"role": "user", "content": prompt})

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    top_p=self.top_p,
                    stream=stream,
                )

                if not stream:
                    return response.choices[0].message.content

                chunks = []
                for chunk in response:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        chunks.append(delta.content)
                return "".join(chunks)

            except Exception as exc:
                last_error = exc
                attempt += 1
                if attempt > self.max_retries:
                    raise last_error
                time.sleep(backoff)
                backoff *= 2

        if last_error:
            raise last_error
        raise RuntimeError("Failed to obtain completion without raising an exception.")
