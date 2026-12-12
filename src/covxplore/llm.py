from langchain_core.language_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from openai import omit

from covxplore.config import get_settings


def build_llm(model: str | None = None) -> BaseChatModel:
    settings = get_settings()
    provider = (settings.llm_provider or "deepseek").strip().lower()
    common = dict(temperature=settings.llm_temperature, timeout=settings.llm_timeout_sec)
    if provider == "deepseek":
        return ChatDeepSeek(
            **common,
            model=(model or settings.deepseek_model).strip().removeprefix("deepseek/").removeprefix("openrouter/"),
            base_url=settings.deepseek_base_url,
            api_key=settings.deepseek_api_key,
            max_retries=settings.llm_max_retries,
        )
    if provider == "local":
        return ChatOpenAI(
            **common,
            model=(model or settings.local_model).strip().removeprefix("openai/"),
            base_url=settings.local_base_url,
            api_key=settings.local_api_key or "unused",
            model_kwargs={} if settings.local_api_key else {"extra_headers": {"Authorization": omit}},
            max_retries=0,
            use_responses_api=False,
        )
    raise ValueError(f"Unsupported LLM provider {settings.llm_provider!r}. Available: deepseek, local")
