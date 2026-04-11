from typing import Optional

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from agent.providers.base import ProviderSession
from agent.providers.litellm_provider import LiteLLMProviderSession, serialize_litellm_tools
from agent.providers.openai import OpenAIProviderSession, serialize_openai_tools
from agent.tools import canonical_tool_definitions
from llm import LITELLM_MODELS, OPENAI_MODELS, Llm


def create_provider_session(
    model: Llm,
    prompt_messages: list[ChatCompletionMessageParam],
    should_generate_images: bool,
    openai_api_key: Optional[str],
    openai_base_url: Optional[str],
    anthropic_api_key: Optional[str],
    gemini_api_key: Optional[str],
    litellm_model: Optional[str] = None,
    litellm_api_key: Optional[str] = None,
    litellm_api_base: Optional[str] = None,
) -> ProviderSession:
    canonical_tools = canonical_tool_definitions(
        image_generation_enabled=should_generate_images
    )

    if model in OPENAI_MODELS:
        if not openai_api_key:
            raise Exception("OpenAI API key is missing.")

        client = AsyncOpenAI(api_key=openai_api_key, base_url=openai_base_url)
        return OpenAIProviderSession(
            client=client,
            model=model,
            prompt_messages=prompt_messages,
            tools=serialize_openai_tools(canonical_tools),
        )

    if model in LITELLM_MODELS:
        if not litellm_model:
            raise Exception("LITELLM_MODEL is not configured.")
        return LiteLLMProviderSession(
            model_string=litellm_model,
            prompt_messages=prompt_messages,
            tools=serialize_litellm_tools(canonical_tools),
            api_key=litellm_api_key,
            api_base=litellm_api_base,
        )

    raise ValueError(f"Unsupported model: {model.value}. Only OpenAI and LiteLLM providers are available in this build.")
