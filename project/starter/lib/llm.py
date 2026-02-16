from typing import List, Optional, Dict, Any
import os
from pydantic import BaseModel
from openai import OpenAI
from lib.messages import (
    AnyMessage,
    TokenUsage,
    AIMessage,
    BaseMessage,
    UserMessage,
)
from lib.tooling import Tool


class LLM:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        tools: Optional[List[Tool]] = None,
        api_key: Optional[str] = None
    ):
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self.tools: Dict[str, Tool] = {
            tool.name: tool for tool in (tools or [])
        }

    def register_tool(self, tool: Tool):
        self.tools[tool.name] = tool

    def _build_payload(self, messages: List[BaseMessage]) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [m.dict() for m in messages],
        }

        if self.tools:
            payload["tools"] = [tool.dict() for tool in self.tools.values()]
            payload["tool_choice"] = "auto"

        return payload

    def _convert_input(self, input: Any) -> List[BaseMessage]:
        if isinstance(input, str):
            return [UserMessage(content=input)]
        elif isinstance(input, BaseMessage):
            return [input]
        elif isinstance(input, list) and all(isinstance(m, BaseMessage) for m in input):
            return input
        else:
            raise ValueError(f"Invalid input type {type(input)}.")

    def invoke(self, 
               input: str | BaseMessage | List[BaseMessage],
               response_format: BaseModel = None,) -> AIMessage:
        messages = self._convert_input(input)
        payload = self._build_payload(messages)

        def is_model_access_error(exc: Exception) -> bool:
            text = f"{exc!r}".lower()
            return (
                "model_not_found" in text
                or "does not have access to model" in text
                or "permissiondeniederror" in text
            )

        candidates: List[str] = []
        if self.model:
            candidates.append(self.model)

        env_primary = os.getenv("OPENAI_CHAT_MODEL")
        if env_primary:
            candidates.append(env_primary)

        env_fallbacks = os.getenv("OPENAI_CHAT_MODEL_FALLBACKS", "")
        for m in [x.strip() for x in env_fallbacks.split(",") if x.strip()]:
            candidates.append(m)

        # Reasonable defaults; we'll try in order until one succeeds.
        candidates.extend([
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
            "gpt-3.5-turbo",
        ])

        # de-dupe, keep order
        seen = set()
        model_candidates: List[str] = []
        for m in candidates:
            if m and m not in seen:
                seen.add(m)
                model_candidates.append(m)

        last_error: Exception | None = None
        response = None
        for model in model_candidates:
            payload["model"] = model
            try:
                if response_format:
                    payload.update({"response_format": response_format})
                    response = self.client.beta.chat.completions.parse(**payload)
                else:
                    response = self.client.chat.completions.create(**payload)
                # Persist the working model for subsequent calls.
                self.model = model
                break
            except Exception as e:
                last_error = e
                if is_model_access_error(e):
                    continue
                raise

        if response is None:
            raise last_error if last_error else RuntimeError("LLM invocation failed")
        choice = response.choices[0]
        message = choice.message

        token_usage = None
        if response.usage:
            token_usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens
            )

        return AIMessage(
            content=message.content,
            tool_calls=message.tool_calls,
            token_usage=token_usage
        )
