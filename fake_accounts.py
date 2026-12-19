"""A stand-in accounts service for the AI services' tests (not used at run
time). It signs access tokens with a throwaway key, serves the JWKS and
answers /usage/user, /usage/reserve, /usage/reserve_beta and /usage/settle
like the real one, keeping the users and the ledger in memory. The real
service's side of the same contract is tested against Postgres in
poc/accounts/tests/test_usage.py, including through ai_auth itself.

    fake = FakeAccounts(caps={"expand": 1}, beta_caps={"expand": 1}, tooling_caps={"expand": 1})
    fake.install(monkeypatch)          # ai_auth talks to the fake
    headers = fake.headers()           # Authorization + X-Request-ID
    fake.calls                         # every path ai_auth asked for
"""

from __future__ import annotations

import datetime as dt
import json
import time
import uuid
from typing import Dict, List, Optional

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.algorithms import ECAlgorithm

import ai_auth

INTERNAL_SECRET = "test-internal-secret"
RESETS_AT = "2026-12-01T00:00:00+00:00"


class FakeAccounts:
    def __init__(
        self,
        caps: Optional[Dict[str, int]] = None,
        beta_caps: Optional[Dict[str, int]] = None,
        tooling_caps: Optional[Dict[str, int]] = None,
    ):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.kid = "fake-kid"
        self.user_id = uuid.uuid4()
        # The live accounts; discard one to delete it.
        self.users = {self.user_id}
        self.caps = caps or {}
        self.beta_caps = beta_caps or {}
        self.tooling_caps = tooling_caps or {}
        self.reachable = True
        self.rows: Dict[str, dict] = {}  # request_id -> {feature, status, account}
        self.settles: List[dict] = []
        # A test's knob on /usage/settle only, to prove settle no longer
        # sits on the response path (api #123, #112 follow-up).
        self.settle_delay: float = 0.0
        # Every request ai_auth sent here, by path, in order -- answered or
        # not (reachable False still logs the attempt).
        self.calls: List[str] = []

    # -- what the app holds -------------------------------------------------

    def token(self, expires_in: int = 3600, user_id: Optional[uuid.UUID] = None) -> str:
        now = dt.datetime.now(dt.timezone.utc)
        claims = {
            "iss": ai_auth.ISSUER,
            "aud": ai_auth.AUDIENCE,
            "sub": str(user_id or self.user_id),
            "iat": int(now.timestamp()),
            "exp": int((now + dt.timedelta(seconds=expires_in)).timestamp()),
        }
        return jwt.encode(claims, self.key, algorithm="ES256", headers={"kid": self.kid})

    def headers(self, **token_kw) -> Dict[str, str]:
        return {"Authorization": "Bearer " + self.token(**token_kw), "X-Request-ID": str(uuid.uuid4())}

    # -- what the tests read ------------------------------------------------

    def charged(self, feature: str) -> int:
        return sum(1 for r in self.rows.values() if r["feature"] == feature and r["status"] != "failed")

    def beta_charged(self, feature: str) -> int:
        return sum(
            1 for r in self.rows.values()
            if r["feature"] == feature and r["account"] == "beta" and r["status"] != "failed"
        )

    def tooling_charged(self, feature: str) -> int:
        return sum(
            1 for r in self.rows.values()
            if r["feature"] == feature and r["account"] == "tooling" and r["status"] != "failed"
        )

    def statuses(self, feature: str) -> List[str]:
        return [r["status"] for r in self.rows.values() if r["feature"] == feature]

    def wait_for_settle(self, feature: str, timeout: float = 2.0) -> None:
        """Settles land after the response now (ai_auth, api #123): polls
        until nothing for `feature` is still `pending`, for a test that
        wants to read the ledger right after a request. A settle designed
        to never land (accounts unreachable) must not be waited for with
        this -- it would just time out."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if "pending" not in self.statuses(feature):
                return
            time.sleep(0.01)
        raise AssertionError("settle for {} did not land within {}s".format(feature, timeout))

    # -- the service --------------------------------------------------------

    def install(self, monkeypatch) -> None:
        monkeypatch.setattr(ai_auth, "TRANSPORT", httpx.MockTransport(self.handle))
        monkeypatch.setenv("ACCOUNTS_INTERNAL_SECRET", INTERNAL_SECRET)
        monkeypatch.setattr(ai_auth, "JWKS", ai_auth._Jwks())

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request.url.path)
        if not self.reachable:
            raise httpx.ConnectError("accounts down", request=request)
        if request.url.path == "/.well-known/jwks.json":
            jwk = json.loads(ECAlgorithm.to_jwk(self.key.public_key()))
            return httpx.Response(200, json={"keys": [dict(jwk, kid=self.kid, alg="ES256", use="sig")]})
        if request.headers.get("X-Internal-Secret") != INTERNAL_SECRET:
            return httpx.Response(403, json={"detail": "internal route"})
        body = json.loads(request.content)
        if request.url.path == "/usage/reserve":
            return self._reserve(body)
        if request.url.path == "/usage/reserve_beta":
            return self._reserve_beta(body)
        if request.url.path == "/usage/user":
            if uuid.UUID(body["user_id"]) not in self.users:
                return httpx.Response(401, json={"reason": "unknown_user"})
            return httpx.Response(200, json={"user_id": body["user_id"]})
        if request.url.path == "/usage/settle":
            return self._settle(body)
        return httpx.Response(404)

    def _reserve(self, body: dict) -> httpx.Response:
        feature = body["feature"]
        if uuid.UUID(body["user_id"]) not in self.users:
            return httpx.Response(401, json={"reason": "unknown_user"})
        if body["request_id"] in self.rows and self.rows[body["request_id"]]["status"] != "failed":
            return httpx.Response(409, json={"reason": "duplicate_request"})
        cap = self.caps.get(feature)
        if cap is not None and self.charged(feature) >= cap:
            return httpx.Response(
                429,
                json={"reason": "quota", "feature": feature, "plan": "free", "limit": cap, "resets_at": RESETS_AT},
            )
        self.rows[body["request_id"]] = {"feature": feature, "status": "pending", "account": None}
        return httpx.Response(200, json={"request_id": body["request_id"]})

    def _reserve_beta(self, body: dict) -> httpx.Response:
        feature = body["feature"]
        account = body.get("account", "beta")
        caps = self.beta_caps if account == "beta" else self.tooling_caps
        charged = self.beta_charged if account == "beta" else self.tooling_charged
        if body["request_id"] in self.rows and self.rows[body["request_id"]]["status"] != "failed":
            return httpx.Response(409, json={"reason": "duplicate_request"})
        cap = caps.get(feature)
        if cap is not None and charged(feature) >= cap:
            return httpx.Response(
                429,
                json={"reason": "quota", "feature": feature, "plan": account, "limit": cap, "resets_at": RESETS_AT},
            )
        self.rows[body["request_id"]] = {"feature": feature, "status": "pending", "account": account}
        return httpx.Response(200, json={"request_id": body["request_id"], "plan": account})

    def _settle(self, body: dict) -> httpx.Response:
        if self.settle_delay:
            time.sleep(self.settle_delay)
        self.settles.append(body)
        row = self.rows.get(body["request_id"])
        if row is None:
            return httpx.Response(404, json={"reason": "unknown_request"})
        if row["status"] == "pending":
            row["status"] = body["status"]
        return httpx.Response(200, json={"status": row["status"]})
