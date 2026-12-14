from pathlib import Path

import pytest

from techbot.settings import PROJECT_ROOT, ConfigError, load_settings, resolve_path


class TestBackendResolution:
    def test_auto_without_key_means_no_llm(self):
        assert load_settings({}).llm_backend == "none"

    def test_auto_with_key_means_groq(self):
        assert load_settings({"GROQ_API_KEY": "abc"}).llm_backend == "groq"

    @pytest.mark.parametrize("backend", ["groq", "ollama", "none"])
    def test_explicit_backend_is_kept(self, backend):
        assert load_settings({"LLM_BACKEND": backend}).llm_backend == backend

    def test_backend_is_case_insensitive(self):
        assert load_settings({"LLM_BACKEND": "OLLAMA"}).llm_backend == "ollama"

    def test_unknown_backend_is_rejected(self):
        with pytest.raises(ConfigError, match="LLM_BACKEND"):
            load_settings({"LLM_BACKEND": "gpt"})


class TestValues:
    def test_defaults(self):
        s = load_settings({})
        assert s.groq_model == "openai/gpt-oss-120b"
        assert s.ollama_base_url == "http://localhost:11434/v1"
        assert s.llm_temperature == 0.3
        assert s.llm_timeout_seconds == 60.0
        assert s.embedding_model == "intfloat/multilingual-e5-small"
        assert s.log_level == "INFO"

    def test_overrides_and_whitespace(self):
        s = load_settings({"GROQ_MODEL": "  some/model  ", "OLLAMA_BASE_URL": "http://host:1/v1/"})
        assert s.groq_model == "some/model"
        assert s.ollama_base_url == "http://host:1/v1"

    def test_blank_values_fall_back_to_defaults(self):
        assert load_settings({"GROQ_MODEL": "   "}).groq_model == "openai/gpt-oss-120b"

    @pytest.mark.parametrize(
        ("name", "value"),
        [("LLM_TEMPERATURE", "warm"), ("LLM_TEMPERATURE", "-1"), ("LLM_TIMEOUT_SECONDS", "0")],
    )
    def test_bad_numbers_are_rejected(self, name, value):
        with pytest.raises(ConfigError, match=name):
            load_settings({name: value})

    def test_bad_log_level_is_rejected(self):
        with pytest.raises(ConfigError, match="LOG_LEVEL"):
            load_settings({"LOG_LEVEL": "loud"})

    def test_log_level_is_normalised(self):
        assert load_settings({"LOG_LEVEL": "debug"}).log_level == "DEBUG"


class TestPaths:
    def test_absolute_path_is_unchanged(self, tmp_path):
        assert resolve_path(tmp_path / "x.csv") == tmp_path / "x.csv"

    def test_relative_path_falls_back_to_project_root(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert (
            resolve_path("data/processed/products.csv")
            == PROJECT_ROOT / "data/processed/products.csv"
        )

    def test_relative_path_prefers_the_working_directory(self, tmp_path, monkeypatch):
        (tmp_path / "local.csv").write_text("x")
        monkeypatch.chdir(tmp_path)
        assert resolve_path("local.csv") == Path(tmp_path) / "local.csv"
