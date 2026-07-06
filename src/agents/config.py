from google.adk.models.lite_llm import LiteLlm

from src.llm_config import litellm_completion_kwargs, litellm_model


def build_model() -> LiteLlm:
    """Fresh LiteLlm instance per agent -- avoids sharing mutable client
    state across the multiple agents built in one process."""
    return LiteLlm(model=litellm_model(), **litellm_completion_kwargs())
