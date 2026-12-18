from types import SimpleNamespace

import httpx
import openai
import pytest

from techbot.generation.llm import DEPRECATIONS_URL, LLMClient, LLMError, create_llm
from techbot.settings import load_settings

REQUEST = httpx.Request("POST", "http://test/v1/chat/completions")


def status_error(cls, status):
    return cls("boom", response=httpx.Response(status, request=REQUEST), body=None)


def chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class FakeSDK:
    """Stands in for openai.OpenAI: records calls, replays chunks or raises."""

    def __init__(self, chunks=(), error=None, error_after=None, models=()):
        self.calls = []
        self._chunks, self._error, self._error_after = list(chunks), error, error_after
        self._models = models
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=self._list)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error and self._error_after is None:
            raise self._error
        return self._replay()

    def _replay(self):
        for i, item in enumerate(self._chunks):
            if self._error and self._error_after == i:
                raise self._error
            yield item

    def _list(self):
        if self._error and not self._models:
            raise self._error
        return [SimpleNamespace(id=m) for m in self._models]


def make(sdk, provider="groq", model="test/model"):
    return LLMClient(
        provider=provider,
        base_url="http://test/v1",
        api_key="k",
        model=model,
        temperature=0.3,
        timeout=5,
        client=sdk,
    )


class TestStreaming:
    def test_yields_text_and_skips_empty_chunks(self):
        usage_chunk = SimpleNamespace(choices=[])
        sdk = FakeSDK([chunk("Hel"), chunk(None), usage_chunk, chunk(""), chunk("lo")])
        client = make(sdk)
        assert list(client.stream([{"role": "user", "content": "hi"}])) == ["Hel", "lo"]

    def test_request_parameters(self):
        sdk = FakeSDK([chunk("x")])
        messages = [{"role": "user", "content": "hi"}]
        assert make(sdk).complete(messages) == "x"
        call = sdk.calls[0]
        assert call["model"] == "test/model"
        assert call["messages"] == messages
        assert call["temperature"] == 0.3
        assert call["stream"] is True

    def test_label(self):
        assert make(FakeSDK(), model="a/b").label == "groq:a/b"


class TestErrorTranslation:
    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (status_error(openai.AuthenticationError, 401), "auth"),
            (status_error(openai.PermissionDeniedError, 403), "auth"),
            (status_error(openai.NotFoundError, 404), "model_not_found"),
            (status_error(openai.RateLimitError, 429), "rate_limit"),
            (status_error(openai.BadRequestError, 400), "bad_request"),
            (status_error(openai.InternalServerError, 500), "server"),
            (openai.APITimeoutError(request=REQUEST), "timeout"),
            (openai.APIConnectionError(request=REQUEST), "connection"),
            (ValueError("odd"), "other"),
        ],
    )
    def test_kinds(self, error, kind):
        client = make(FakeSDK(error=error))
        with pytest.raises(LLMError) as info:
            list(client.stream([]))
        assert info.value.kind == kind

    def test_a_retired_groq_model_points_to_the_deprecation_page(self):
        client = make(FakeSDK(error=status_error(openai.NotFoundError, 404)), model="old/model")
        with pytest.raises(LLMError) as info:
            client.complete([])
        assert "old/model" in info.value.message
        assert DEPRECATIONS_URL in info.value.message
        assert "GROQ_MODEL" in info.value.message

    def test_a_missing_ollama_model_says_how_to_pull_it(self):
        sdk = FakeSDK(error=status_error(openai.NotFoundError, 404))
        with pytest.raises(LLMError) as info:
            make(sdk, provider="ollama", model="gemma3:4b").complete([])
        assert "ollama pull gemma3:4b" in info.value.message

    def test_ollama_connection_failure_suggests_starting_the_server(self):
        sdk = FakeSDK(error=openai.APIConnectionError(request=REQUEST))
        with pytest.raises(LLMError) as info:
            make(sdk, provider="ollama").complete([])
        assert "ollama serve" in info.value.message

    def test_failure_in_the_middle_of_a_stream_is_translated_too(self):
        sdk = FakeSDK(
            [chunk("a"), chunk("b")],
            error=openai.APITimeoutError(request=REQUEST),
            error_after=1,
        )
        received = []
        with pytest.raises(LLMError) as info:
            for part in make(sdk).stream([]):
                received.append(part)
        assert received == ["a"]
        assert info.value.kind == "timeout"


class TestCheck:
    def test_model_present(self):
        make(FakeSDK(models=["x/one", "test/model"])).check()

    def test_ollama_latest_tag_is_accepted(self):
        make(FakeSDK(models=["gemma3:4b:latest"]), provider="ollama", model="gemma3:4b").check()

    def test_model_missing_lists_what_is_available(self):
        with pytest.raises(LLMError) as info:
            make(FakeSDK(models=["x/one", "x/two"])).check()
        assert info.value.kind == "model_not_found"
        assert "x/one" in info.value.message and "x/two" in info.value.message

    def test_listing_failure_is_translated(self):
        sdk = FakeSDK(error=status_error(openai.AuthenticationError, 401))
        with pytest.raises(LLMError) as info:
            make(sdk).check()
        assert info.value.kind == "auth"


class TestCreateLlm:
    def test_none_backend_has_no_client(self):
        assert create_llm(load_settings({"LLM_BACKEND": "none"})) is None

    def test_groq_without_a_key_is_a_config_error(self):
        with pytest.raises(LLMError) as info:
            create_llm(load_settings({"LLM_BACKEND": "groq"}))
        assert info.value.kind == "config"
        assert "GROQ_API_KEY" in info.value.message

    def test_groq_client(self):
        settings = load_settings({"GROQ_API_KEY": "secret", "GROQ_MODEL": "a/b"})
        client = create_llm(settings)
        assert (client.provider, client.model) == ("groq", "a/b")
        assert client.base_url == "https://api.groq.com/openai/v1"

    def test_ollama_client(self):
        client = create_llm(load_settings({"LLM_BACKEND": "ollama", "OLLAMA_MODEL": "qwen3:4b"}))
        assert (client.provider, client.model) == ("ollama", "qwen3:4b")
        assert client.base_url == "http://localhost:11434/v1"
