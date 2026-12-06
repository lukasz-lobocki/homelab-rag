"""Settings: defaults, parsing of every value shape, and validation."""

from __future__ import annotations

import pytest

from rag import __version__
from rag.config import DEFAULT_SYSTEM_PROMPT, ConfigError, Settings


def test_defaults_match_the_shipped_configuration(settings):
    assert settings.db_host == "pgvector"
    assert settings.db_port == 5432
    assert settings.db_name == "rag"
    assert settings.db_user == "rag"
    assert settings.openai_base_url == "http://dock.lan:4000/v1"
    assert settings.embed_model == "embed-gemma:300m"
    assert settings.embed_dim == 768
    assert settings.chat_model == "Qwen3.8-Flash"
    assert settings.llm_user_agent == f"homelab-rag/{__version__}"
    assert settings.rag_model_name == "homelab-rag"
    assert settings.top_k == 8
    assert settings.candidates == 40
    assert settings.rrf_k == 60
    assert settings.chunk_size == 1500
    assert settings.chunk_overlap == 200
    assert settings.sync_interval_minutes == 15
    assert settings.log_level == "INFO"
    assert settings.system_prompt == DEFAULT_SYSTEM_PROMPT


def test_blank_variables_fall_back_to_the_default(clean_env):
    clean_env(DB_HOST="   ", DB_PORT="", TOP_K="  ")
    settings = Settings.from_env()
    assert settings.db_host == "pgvector"
    assert settings.db_port == 5432
    assert settings.top_k == 8


def test_values_are_trimmed(make_settings):
    settings = make_settings(DB_HOST=" pgvector.internal\n ", LOG_LEVEL="debug", PAPERLESS_URL="http://a/b///")
    assert settings.db_host == "pgvector.internal"
    assert settings.log_level == "DEBUG"
    assert settings.paperless_url == "http://a/b"


def test_boolean_words(make_settings):
    for text, expected in (("1", True), ("true", True), ("YES", True), ("on", True), ("0", False), ("nope", False)):
        assert make_settings(NEXTCLOUD_FULL_SCAN=text).nextcloud_full_scan is expected


def test_lists_are_split_deduplicated_and_sorted(make_settings):
    settings = make_settings(
        NEXTCLOUD_PATHS="/Dokumenty/, /Dokumenty, Dokumenty/",
        NEXTCLOUD_EXTENSIONS="PDF, .md, MD",
        NEXTCLOUD_EXCLUDE=" *.tmp , node_modules/** ",
    )
    assert settings.nextcloud_paths == ["/Dokumenty/"]
    assert settings.nextcloud_extensions == [".md", ".pdf"]
    assert settings.nextcloud_exclude == ["*.tmp", "node_modules/**"]


def test_folder_normalisation(make_settings):
    assert make_settings(NEXTCLOUD_PATHS="/").nextcloud_paths == ["/"]
    assert make_settings(NEXTCLOUD_PATHS="a/b").nextcloud_paths == ["/a/b/"]
    assert make_settings(NEXTCLOUD_PATHS="//a//b//").nextcloud_paths == ["/a/b/"]


def test_extra_body_is_parsed_as_json(make_settings):
    settings = make_settings(CHAT_EXTRA_BODY='{"enable_thinking": false}', REWRITE_EXTRA_BODY="{}")
    assert settings.chat_extra_body == {"enable_thinking": False}
    assert settings.rewrite_extra_body == {}


@pytest.mark.parametrize("value", ["not json", "[1, 2]", '{"broken": '])
def test_bad_json_is_a_config_error(make_settings, value):
    with pytest.raises(ConfigError, match="CHAT_EXTRA_BODY must be a JSON object"):
        make_settings(CHAT_EXTRA_BODY=value)


@pytest.mark.parametrize("value", ["many", "12.5"])
def test_bad_number_is_a_config_error(make_settings, value):
    with pytest.raises(ConfigError, match="DB_PORT must be a whole number"):
        make_settings(DB_PORT=value)


def test_public_urls_default_to_the_internal_ones(make_settings):
    settings = make_settings(PAPERLESS_URL="http://paperless:8080/", NEXTCLOUD_URL="http://cloud:80/")
    assert settings.paperless_public_url == "http://paperless:8080"
    assert settings.nextcloud_public_url == "http://cloud:80"


def test_public_urls_can_differ(make_settings):
    settings = make_settings(NEXTCLOUD_URL="http://cloud:80", NEXTCLOUD_PUBLIC_URL="https://cloud.example.com/")
    assert settings.nextcloud_url == "http://cloud:80"
    assert settings.nextcloud_public_url == "https://cloud.example.com"


def test_db_password_falls_back_to_postgres_password(make_settings):
    assert make_settings(POSTGRES_PASSWORD="secret").db_password == "secret"
    assert make_settings(DB_PASSWORD="a", POSTGRES_PASSWORD="b").db_password == "a"


def test_floor_is_applied_to_counts(make_settings):
    settings = make_settings(EMBED_BATCH_SIZE="0", SYNC_INTERVAL_MINUTES="0", TOP_K="-3", CANDIDATES="0", RRF_K="0")
    assert settings.embed_batch_size == 1
    assert settings.sync_interval_minutes == 1
    assert settings.top_k == 1
    assert settings.candidates == 1
    assert settings.rrf_k == 1


@pytest.mark.parametrize(
    "variables, message",
    [
        ({"FTS_CONFIG": "simple; DROP TABLE"}, "FTS_CONFIG"),
        ({"FTS_CONFIG": "simple english"}, "FTS_CONFIG"),
        ({"EMBED_DIM": "0"}, "EMBED_DIM must be between 1 and 2000"),
        ({"EMBED_DIM": "2001"}, "EMBED_DIM must be between 1 and 2000"),
        ({"CHUNK_SIZE": "100"}, "CHUNK_SIZE must be at least 200"),
        ({"CHUNK_SIZE": "400", "CHUNK_OVERLAP": "200"}, "CHUNK_OVERLAP must be smaller than half"),
        ({"EMBED_QUERY_TEMPLATE": "query {title}"}, "must contain {text}"),
        ({"EMBED_DOC_TEMPLATE": "doc"}, "must contain {text}"),
    ],
)
def test_validate_rejects_unusable_settings(make_settings, variables, message):
    with pytest.raises(ConfigError, match=message):
        make_settings(**variables)


def test_fts_config_is_lowercased_but_still_validated(make_settings):
    assert make_settings(FTS_CONFIG="Simple").fts_config == "simple"


def test_index_identity_covers_the_four_baked_settings(make_settings):
    settings = make_settings(EMBED_MODEL="m", EMBED_DIM="10", EMBED_DOC_TEMPLATE="T {text}", FTS_CONFIG="english")
    assert settings.index_identity() == {
        "embed_model": "m",
        "embed_dim": "10",
        "embed_doc_template": "T {text}",
        "fts_config": "english",
    }


def test_db_kwargs_use_the_driver_names(settings):
    assert settings.db_kwargs == {
        "host": "pgvector",
        "port": 5432,
        "dbname": "rag",
        "user": "rag",
        "password": "",
    }


def test_validate_sources_names_every_missing_credential(make_settings):
    settings = make_settings()
    with pytest.raises(ConfigError, match=r"PAPERLESS_TOKEN, NEXTCLOUD_USER, NEXTCLOUD_APP_PASSWORD"):
        settings.validate_sources()


def test_validate_sources_accepts_disabled_sources(make_settings):
    make_settings(PAPERLESS_ENABLED="false", NEXTCLOUD_ENABLED="false").validate_sources()


def test_validate_sources_passes_when_credentials_are_present(make_settings):
    make_settings(
        PAPERLESS_TOKEN="t", NEXTCLOUD_USER="u", NEXTCLOUD_APP_PASSWORD="p", PAPERLESS_ENABLED="false"
    ).validate_sources()


def test_settings_are_frozen(settings):
    with pytest.raises(Exception):
        settings.db_host = "elsewhere"  # type: ignore[misc]
