"""LiteLLM provider implementation.

Routes to any model LiteLLM supports by its LiteLLM name, e.g.
``anthropic/claude-haiku-4-5``, ``vertex_ai/gemini-2.5-flash`` or
``litellm_proxy/<model>``. Credentials come from each provider's usual
environment variables, read by LiteLLM itself.
"""

import os

import openai

from .pricing import calculate_cost
from .provider import LLMProviderError, LLMResponse, extract_openai_usage


class LiteLLMProvider:
    """LLM provider backed by the LiteLLM SDK."""

    def __init__(self, model: str | None = None, base_url: str | None = None):
        """Initialize the provider.

        Args:
            model: LiteLLM model name, e.g. "anthropic/claude-haiku-4-5". Required,
                   since LiteLLM has no single default model.
            base_url: Optional API base, e.g. a LiteLLM proxy or self-hosted endpoint.
                      Can also be set via LLM_BASE_URL env var.
        """
        if not model:
            raise ValueError(
                "LLM_MODEL is required for the LiteLLM provider "
                "(e.g. anthropic/claude-haiku-4-5)"
            )
        self._model = model
        self._base_url = base_url or os.environ.get("LLM_BASE_URL")

    @property
    def model(self) -> str:
        """Return the model name."""
        return self._model

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Complete a prompt through LiteLLM."""
        try:
            import litellm
        except ImportError as e:
            raise ImportError(
                "The LiteLLM provider needs the litellm extra: "
                "pip install 'noodles[litellm]'"
            ) from e

        try:
            response = await litellm.acompletion(
                model=self._model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                api_base=self._base_url,
                drop_params=True,
            )
        except litellm.AuthenticationError as e:
            raise LLMProviderError(
                "Authentication failed. Check the API key for this model's provider.",
                "LiteLLM",
                e,
            ) from e
        except litellm.RateLimitError as e:
            raise LLMProviderError(
                "Rate limit exceeded. Please try again later.",
                "LiteLLM",
                e,
                retryable=True,
            ) from e
        except (
            litellm.APIConnectionError,
            litellm.Timeout,
            litellm.InternalServerError,
            litellm.ServiceUnavailableError,
        ) as e:
            raise LLMProviderError(
                f"Provider unavailable: {e}",
                "LiteLLM",
                e,
                retryable=True,
            ) from e
        # LiteLLM's other exceptions subclass the OpenAI SDK's errors.
        except openai.APIError as e:
            raise LLMProviderError(
                f"API error: {e}",
                "LiteLLM",
                e,
            ) from e

        text = response.choices[0].message.content or ""
        input_tokens, output_tokens = extract_openai_usage(response)
        # LiteLLM prices the call from its model cost map; it is None for models
        # the map does not know (e.g. a proxy alias), so fall back to the table here.
        cost_usd = response._hidden_params.get("response_cost")
        if cost_usd is None:
            cost_usd = calculate_cost(self._model, input_tokens, output_tokens)

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            model=self._model,
        )
