"""DASHSCOPE_BASE_URL is an environment setting with the China endpoint as
its default (api #196, so a US build can point /generate elsewhere)."""

from __future__ import annotations

import importlib.util
import os
import unittest
from unittest import mock

import config

DEFAULT = "https://dashscope.aliyuncs.com/api/v1"


def _fresh_config(env):
    """Run config.py again under `env` without touching the loaded module or
    reading a local .env."""
    spec = importlib.util.spec_from_file_location("config_fresh", config.__file__)
    module = importlib.util.module_from_spec(spec)
    cleaned = {k: v for k, v in os.environ.items() if k != "DASHSCOPE_BASE_URL"}
    cleaned.update(env)
    with mock.patch.dict(os.environ, cleaned, clear=True), \
            mock.patch("dotenv.load_dotenv"):
        spec.loader.exec_module(module)
    return module


class DashscopeBaseUrlTests(unittest.TestCase):
    def test_default_is_the_beijing_endpoint(self):
        self.assertEqual(_fresh_config({}).DASHSCOPE_BASE_URL, DEFAULT)

    def test_environment_overrides_it(self):
        url = "https://dashscope-us.example.com/api/v1"
        module = _fresh_config({"DASHSCOPE_BASE_URL": url})
        self.assertEqual(module.DASHSCOPE_BASE_URL, url)


if __name__ == "__main__":
    unittest.main()
