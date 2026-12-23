"""LLM_BASE_URL is an environment setting with the China DashScope endpoint
as its default (api #196, so a US build can point the service elsewhere)."""

from __future__ import annotations

import importlib.util
from unittest import mock

import config

DEFAULT = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _fresh_config(monkeypatch, base_url):
    """Run config.py again with LLM_BASE_URL set (None: unset), without
    touching the loaded module or reading a local .env."""
    if base_url is None:
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("LLM_BASE_URL", base_url)
    spec = importlib.util.spec_from_file_location("config_fresh", config.__file__)
    module = importlib.util.module_from_spec(spec)
    with mock.patch("dotenv.load_dotenv"):
        spec.loader.exec_module(module)
    return module


def test_default_is_the_dashscope_endpoint(monkeypatch):
    assert _fresh_config(monkeypatch, None).LLM_BASE_URL == DEFAULT


def test_empty_value_keeps_the_default(monkeypatch):
    assert _fresh_config(monkeypatch, "").LLM_BASE_URL == DEFAULT


def test_environment_overrides_it(monkeypatch):
    url = "https://us.example.com/v1"
    assert _fresh_config(monkeypatch, url).LLM_BASE_URL == url
