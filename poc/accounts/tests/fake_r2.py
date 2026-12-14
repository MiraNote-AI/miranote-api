"""A stand-in for R2's S3 API, at the HTTP level: a botocore before-send
hook answers every request a Storage client would send, so nothing leaves
the process. Like fake_appstore.py, it fakes the other side, not our code:
HeadObject and DeleteObjects get S3's status codes and XML. Presigned URLs
are local; check_signature() recomputes their SigV4 query signature
independently of botocore."""

from __future__ import annotations

import hashlib
import hmac
import threading
from typing import Dict, List, Mapping, Optional, Set, Tuple
from urllib.parse import parse_qsl, quote, unquote, urlsplit
from xml.etree import ElementTree

from botocore.awsrequest import AWSResponse

# .invalid never resolves (RFC 2606): a request that got past the hook
# could not reach anything either.
ENDPOINT = "https://test-account.us.r2.invalid"
BUCKET = "miranote-shared-test"
ACCESS_KEY_ID = "test-access-key-id"
SECRET_ACCESS_KEY = "test-secret-access-key"
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def key(collection_id, asset_id) -> str:
    return "c/{}/{}".format(collection_id, asset_id)


class _Body:
    def __init__(self, data: bytes):
        self.data = data

    def stream(self, **_):
        yield self.data


def _answer(url: str, status: int, body: bytes = b"", headers: Optional[Dict[str, str]] = None) -> AWSResponse:
    return AWSResponse(url, status, dict({"Content-Length": str(len(body))}, **(headers or {})), _Body(body))


class FakeR2:
    def __init__(self):
        self.objects: Dict[str, int] = {}  # key -> size
        self.requests: List[Tuple[str, str]] = []  # (method, path and query)
        self.down = False  # every request answers 503
        self.refuse: Set[str] = set()  # keys DeleteObjects reports as errors, and DeleteObject refuses (500)
        self.batch_error: Optional[Tuple[int, str]] = None  # (status, code): DeleteObjects itself is refused
        self._lock = threading.Lock()

    def install(self, client) -> None:
        client.meta.events.register("before-send.s3", self._send)

    def put(self, collection_id, asset_id, size: int) -> None:
        """What the phone's presigned PUT does."""
        self.objects[key(collection_id, asset_id)] = size

    def calls(self, method: str) -> List[str]:
        return [where for m, where in self.requests if m == method]

    def _send(self, request, **_):
        parts = urlsplit(request.url)
        with self._lock:
            self.requests.append((request.method, parts.path + ("?" + parts.query if parts.query else "")))
        if not request.url.startswith("{}/{}".format(ENDPOINT, BUCKET)):
            return _answer(request.url, 400, b"<Error><Code>WrongEndpoint</Code></Error>")
        authorization = request.headers.get("Authorization", b"")
        if isinstance(authorization, bytes):
            authorization = authorization.decode()
        if not authorization.startswith("AWS4-HMAC-SHA256 Credential={}/".format(ACCESS_KEY_ID)):
            return _answer(request.url, 403, b"<Error><Code>AccessDenied</Code></Error>")
        if self.down:
            return _answer(request.url, 503, b"<Error><Code>ServiceUnavailable</Code><Message>down</Message></Error>")
        name = unquote(parts.path[len("/" + BUCKET + "/"):])
        if request.method == "HEAD":
            size = self.objects.get(name)
            if size is None:
                return _answer(request.url, 404)
            return AWSResponse(request.url, 200, {"Content-Length": str(size), "ETag": '"etag"'}, _Body(b""))
        if request.method == "POST" and parts.query == "delete":
            if self.batch_error is not None:
                status, code = self.batch_error
                body = "<Error><Code>{}</Code><Message>refused</Message></Error>".format(code).encode()
                return _answer(request.url, status, body)
            return self._delete(request)
        if request.method == "DELETE" and name:
            if name in self.refuse:
                return _answer(request.url, 500, b"<Error><Code>InternalError</Code><Message>x</Message></Error>")
            self.objects.pop(name, None)  # 204 with no object too, as in S3
            return _answer(request.url, 204)
        return _answer(request.url, 501, b"<Error><Code>NotImplemented</Code></Error>")

    def _delete(self, request) -> AWSResponse:
        body = request.body if isinstance(request.body, bytes) else request.body.read()
        keys = [node.text for node in ElementTree.fromstring(body).iter(S3_NS + "Key")]
        out = ['<?xml version="1.0" encoding="UTF-8"?><DeleteResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">']
        for name in keys:
            if name in self.refuse:
                out.append("<Error><Key>{}</Key><Code>InternalError</Code><Message>try again</Message></Error>".format(name))
            else:
                self.objects.pop(name, None)  # a missing key is deleted too, as in S3
                out.append("<Deleted><Key>{}</Key></Deleted>".format(name))
        out.append("</DeleteResult>")
        return _answer(request.url, 200, "".join(out).encode())


def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


def check_signature(url: str, method: str, headers: Mapping[str, str], secret: str = SECRET_ACCESS_KEY) -> bool:
    """Whether the URL's X-Amz-Signature is the SigV4 query signature of
    this method, these headers and the URL's own parameters (AWS SigV4,
    "Authenticating requests: using query parameters"). A request whose
    signed headers differ, such as another Content-Type or Content-Length,
    gets another signature, and R2 refuses it."""
    parts = urlsplit(url)
    params = parse_qsl(parts.query, keep_blank_values=True)
    values = dict(params)
    canonical_query = "&".join(
        "{}={}".format(quote(k, safe="-_.~"), quote(v, safe="-_.~"))
        for k, v in sorted(p for p in params if p[0] != "X-Amz-Signature")
    )
    signed = values["X-Amz-SignedHeaders"].split(";")
    given = {k.lower(): str(v).strip() for k, v in headers.items()}
    given["host"] = parts.netloc
    if not all(name in given for name in signed):
        return False
    canonical = "\n".join(
        [
            method,
            parts.path,
            canonical_query,
            "".join("{}:{}\n".format(name, given[name]) for name in signed),
            ";".join(signed),
            "UNSIGNED-PAYLOAD",
        ]
    )
    scope = values["X-Amz-Credential"].split("/", 1)[1]
    to_sign = "\n".join(
        ["AWS4-HMAC-SHA256", values["X-Amz-Date"], scope, hashlib.sha256(canonical.encode()).hexdigest()]
    )
    signing_key = ("AWS4" + secret).encode()
    for part in scope.split("/"):
        signing_key = _hmac(signing_key, part)
    expected = hmac.new(signing_key, to_sign.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, values["X-Amz-Signature"])
