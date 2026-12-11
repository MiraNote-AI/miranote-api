"""How /generate behaves when the image provider is out of quota.

Ten concurrent generations exhausted the provider's quota and every rejection
reached the client as a bare 500, which a tester cannot tell apart from a
crash. These tests pin the three properties that fix needs: the failure is
distinguishable, it does not latch, and it does not retry.
"""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest import mock

import httpx
import pytest
from fastapi import HTTPException

import config
import main
from tests.gemini_path import serving_gemini
from tests.test_fallback import RATE_LIMITED

# The service requires a beta token on every request except /health. These
# tests are about quota handling, so they authenticate and leave the gate's
# own behaviour to tests/test_beta_auth.py and tests/test_beta_gate.py.
os.environ["BETA_TOKENS"] = "test-token"


@pytest.fixture(autouse=True)
def _beta_accounts(monkeypatch):
    """/generate is metered (image_generate); the beta token now reserves
    against the accounts service too (api #41)."""
    from fake_accounts import FakeAccounts

    FakeAccounts().install(monkeypatch)
    monkeypatch.setenv("METER_BETA_TOKENS", "1")  # the metered beta path (api #41; off by default)


class QuotaExhaustionTests(unittest.TestCase):
    def _client_raising(self, text):
        client = mock.Mock()
        client.models.generate_content.side_effect = Exception(text)
        return client

    def test_quota_is_not_a_500(self):
        client = self._client_raising(RATE_LIMITED)
        with mock.patch.object(main, "_get_client", return_value=client):
            with self.assertRaises(HTTPException) as caught:
                main._call_model("a cat", "1:1", config.MODEL_ID)
        self.assertEqual(caught.exception.status_code, 503)

    def test_the_message_tells_a_tester_what_to_do(self):
        client = self._client_raising(RATE_LIMITED)
        with mock.patch.object(main, "_get_client", return_value=client):
            with self.assertRaises(HTTPException) as caught:
                main._call_model("a cat", "1:1", config.MODEL_ID)
        detail = caught.exception.detail.lower()
        self.assertNotIn("resource_exhausted", detail, "raw provider text leaked")
        self.assertTrue(
            "again" in detail or "busy" in detail,
            "detail does not tell the tester what to do: " + repr(caught.exception.detail),
        )

    def test_quota_is_not_retried(self):
        """Section 7 of the deploy spec rules out automatic retry."""
        client = self._client_raising(RATE_LIMITED)
        with mock.patch.object(main, "_get_client", return_value=client):
            with self.assertRaises(HTTPException):
                main._call_model("a cat", "1:1", config.MODEL_ID)
        # At most one call per image, never more. An exact count would pin
        # ThreadPoolExecutor's short-circuit behaviour on the first raised
        # result rather than the property being asserted, which is that a
        # quota rejection is not retried.
        self.assertLessEqual(
            client.models.generate_content.call_count,
            config.NUMBER_OF_IMAGES,
            "the image model was called more times than there are images",
        )

    def test_an_unrelated_failure_still_propagates(self):
        client = self._client_raising("500 INTERNAL")
        with mock.patch.object(main, "_get_client", return_value=client):
            with self.assertRaises(Exception) as caught:
                main._call_model("a cat", "1:1", config.MODEL_ID)
        self.assertNotIsInstance(caught.exception, HTTPException)


class QuotaOverTheWireTests(unittest.IsolatedAsyncioTestCase):
    """The status a tester's phone actually receives.

    _call_model runs on a worker thread via asyncio.to_thread, so raising
    HTTPException there only helps if it survives that boundary and reaches
    FastAPI's handler. Asserting on _call_model alone would not show that.
    """

    async def test_generate_answers_503_rather_than_500(self):

        stub = mock.Mock()
        stub.models.generate_content.side_effect = Exception(RATE_LIMITED)

        with serving_gemini(), \
                mock.patch.object(main, "_get_client", return_value=stub):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app),
                base_url="http://probe",
                headers={"Authorization": "Bearer test-token"},
            ) as client:
                response = await client.post(
                    "/generate",
                    json={"command": "sticker", "prompt": "a cat", "expand": False},
                )

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("RESOURCE_EXHAUSTED", response.text)

    async def test_a_quota_failure_releases_the_concurrency_slot(self):
        """The two changes that met in this file must not wedge each other.

        The concurrency cap is held for the whole handler, and a quota
        rejection raises out of _call_model on a worker thread. If that path
        failed to release, the first few quota errors would exhaust the cap
        and /generate would hang for the life of the process -- a far worse
        failure than the 500 this branch set out to fix.
        """
        main._generate_semaphore = None
        self.addCleanup(setattr, main, "_generate_semaphore", None)

        stub = mock.Mock()
        stub.models.generate_content.side_effect = Exception(RATE_LIMITED)
        attempts = main.GENERATE_CONCURRENCY + 2

        with serving_gemini(), \
                mock.patch.object(main, "_get_client", return_value=stub):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app),
                base_url="http://probe",
                headers={"Authorization": "Bearer test-token"},
            ) as client:
                for attempt in range(attempts):
                    try:
                        # Bounded on purpose: a leaked slot shows up as a
                        # permanent hang, and a hanging test tells CI nothing
                        # except that the runner timed out.
                        response = await asyncio.wait_for(
                            client.post(
                                "/generate",
                                json={
                                    "command": "sticker",
                                    "prompt": "a cat",
                                    "expand": False,
                                },
                            ),
                            timeout=10.0,
                        )
                    except asyncio.TimeoutError:
                        self.fail(
                            "request {} blocked forever; earlier quota failures "
                            "never released their concurrency slots".format(attempt)
                        )
                    self.assertEqual(response.status_code, 503)

        self.assertEqual(
            main._generate_semaphore._value,
            main.GENERATE_CONCURRENCY,
            "quota failures leaked concurrency slots",
        )


if __name__ == "__main__":
    unittest.main()
