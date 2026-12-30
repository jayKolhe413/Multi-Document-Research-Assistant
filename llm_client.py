"""
One place to create the chat model and the embedding model.

Supports Google Gemini (free-tier friendly, default when GOOGLE_API_KEY is set)
and OpenAI. Creating model objects in one module means every other file in the
project stays provider-agnostic.
"""

from functools import lru_cache

import config


@lru_cache(maxsize=1)
def get_chat_model():
    """
    Create (or reuse) the chat model used for every LLM call.

    The chat model does two jobs in this project: writing alternative versions
    of the user's question, and writing the final answer from the retrieved
    context.

    Returns:
        A configured LangChain chat model (Gemini or OpenAI).

    Raises:
        ValueError: If the active provider's API key is missing or provider is invalid.
    """
    config.check_api_key()

    if config.LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.GEMINI_CHAT_MODEL,
            temperature=config.LLM_TEMPERATURE,
            google_api_key=config.GOOGLE_API_KEY,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.OPENAI_CHAT_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.OPENAI_API_KEY,
    )


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Create (or reuse) the embedding model used to build and query the vector index.

    An embedding turns a piece of text into a list of numbers (a vector).
    Texts with similar meaning get similar vectors, which is what makes
    "search by meaning" possible.

    Returns:
        A configured LangChain embeddings model (Gemini or OpenAI).

    Raises:
        ValueError: If the active provider's API key is missing or provider is invalid.
    """
    config.check_api_key()

    if config.LLM_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=config.GEMINI_EMBEDDING_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.OPENAI_EMBEDDING_MODEL,
        api_key=config.OPENAI_API_KEY,
    )
