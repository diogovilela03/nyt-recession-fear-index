from pathlib import Path

import pytest
import requests
import responses

from fearindex.data.cache import CacheWriteError, RawCache, cache_key, public_params
from fearindex.data.http import cached_get

URL = "https://example.test/query"


def test_public_params_strips_secrets() -> None:
    params = {"function": "NEWS", "apikey": "k1", "apiKey": "k2", "api_key": "k3", "api-key": "k4"}
    assert public_params(params) == {"function": "NEWS"}


def test_cache_key_ignores_secret_and_param_order() -> None:
    a = cache_key("av", URL, {"b": 2, "a": 1, "apikey": "one"})
    b = cache_key("av", URL, {"a": 1, "b": 2, "apikey": "two"})
    assert a == b
    assert a != cache_key("av", URL, {"a": 1, "b": 3})


def test_put_then_get_roundtrip_without_secret(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    path = cache.put("av", URL, {"q": "x", "apikey": "SECRET"}, 200, {"feed": []})
    assert "SECRET" not in path.read_text(encoding="utf-8")
    record = cache.get("av", URL, {"q": "x", "apikey": "other"})
    assert record is not None
    assert record["body"] == {"feed": []}
    assert record["status_code"] == 200


def test_put_refuses_to_overwrite(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    cache.put("av", URL, {"q": "x"}, 200, {"v": 1})
    with pytest.raises(CacheWriteError):
        cache.put("av", URL, {"q": "x"}, 200, {"v": 2})


def test_gzip_roundtrip_and_suffix(tmp_path: Path) -> None:
    cache = RawCache(tmp_path, compress=True)
    path = cache.put("nyt", URL, {"api-key": "S"}, 200, {"docs": ["é", 1]})
    assert path.name.endswith(".json.gz")
    assert cache.get("nyt", URL, {}) == {**cache.get("nyt", URL, {}), "body": {"docs": ["é", 1]}}
    assert cache.has("nyt", URL, {})


def test_compressed_cache_reads_old_uncompressed_entries(tmp_path: Path) -> None:
    RawCache(tmp_path).put("nyt", URL, {}, 200, {"v": 1})
    gz_cache = RawCache(tmp_path, compress=True)
    assert gz_cache.get("nyt", URL, {})["body"] == {"v": 1}
    with pytest.raises(CacheWriteError):
        gz_cache.put("nyt", URL, {}, 200, {"v": 2})


def test_get_missing_returns_none(tmp_path: Path) -> None:
    assert RawCache(tmp_path).get("av", URL, {"q": "nothing"}) is None


@responses.activate
def test_cached_get_fetches_once_then_serves_from_disk(tmp_path: Path) -> None:
    responses.get(URL, json={"ok": True}, status=200)
    cache = RawCache(tmp_path)
    with requests.Session() as session:
        first = cached_get(session, cache, "av", URL, {"q": "a", "apikey": "k"})
        second = cached_get(session, cache, "av", URL, {"q": "a", "apikey": "k"})
    assert first.body == {"ok": True}
    assert not first.from_cache
    assert second.from_cache
    assert len(responses.calls) == 1


@responses.activate
def test_cached_get_logs_http_errors_without_caching(tmp_path: Path) -> None:
    responses.get(URL, body="Unauthorized.", status=401, content_type="text/plain")
    responses.get(URL, json={"ok": True}, status=200)
    cache = RawCache(tmp_path)
    with requests.Session() as session:
        first = cached_get(session, cache, "ss", URL, {"apikey": "SECRET"})
        second = cached_get(session, cache, "ss", URL, {"apikey": "SECRET"})
    assert first.error is not None
    assert "401" in first.error
    assert second.body == {"ok": True}
    assert not second.from_cache
    error_files = list((tmp_path / "ss" / "_errors").glob("*.json"))
    assert len(error_files) == 1
    assert "SECRET" not in error_files[0].read_text(encoding="utf-8")


@responses.activate
def test_cached_get_stores_text_for_non_json(tmp_path: Path) -> None:
    responses.get(URL, body="User-agent: *", status=200, content_type="text/plain")
    with requests.Session() as session:
        result = cached_get(session, RawCache(tmp_path), "ss", URL)
    assert result.body == "User-agent: *"


@responses.activate
def test_cached_get_falls_back_to_text_on_bad_json(tmp_path: Path) -> None:
    responses.get(URL, body="not json", status=200, content_type="application/json")
    with requests.Session() as session:
        result = cached_get(session, RawCache(tmp_path), "ss", URL)
    assert result.body == "not json"
