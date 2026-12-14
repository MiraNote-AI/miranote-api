"""The R2 bucket of shared files (collaboration design 6.3, 6.4; api #175).

Files go straight between the phone and R2 with presigned URLs; this
service never carries their bytes. An object's key is
c/<collection_id>/<asset_id>, with no title or name in it.

boto3, not aioboto3. Presigning is local (no network) and is most of what
the service does with R2. The only network calls are a HEAD per pending
file at a page save and a DeleteObjects per thousand keys in the hourly
pass, or a DeleteObject per key when R2 refuses the batch call; they run
in a thread (asyncio.to_thread). aioboto3 would add
aiobotocore and aiohttp, and pins botocore to a narrow range. boto3 1.42 is
the last line for Python 3.9 (README, Sharing API, Files).

Optional, like the App Store settings: without the four R2_* settings,
from_config() returns None and the file routes answer 503
storage_unavailable; everything else runs.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import boto3.session
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

import config

log = logging.getLogger("accounts.storage")

PUT_TTL = dt.timedelta(minutes=15)  # design 6.3
GET_TTL = dt.timedelta(hours=1)
DELETE_BATCH = 1000  # DeleteObjects takes at most 1,000 keys


class StorageError(Exception):
    """R2 did not answer, or answered with an error. Never quotes a key's
    signature or the credentials."""


class BatchRefused(StorageError):
    """R2 refused DeleteObjects itself with a client error that is not about
    the credentials (such as NotImplemented, InvalidRequest, BadDigest: R2
    may refuse the body checksum botocore 1.42 sends). The keys can still go
    one by one with DeleteObject, which has no body."""

    def __init__(self, code: str):
        super().__init__("DeleteObjects refused: {}".format(code))
        self.code = code


# Credential problems: every other call would fail the same way.
AUTH_CODES = frozenset({
    "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken", "InvalidToken",
    "Unauthorized", "AuthorizationHeaderMalformed",
})


def _error(exc: ClientError) -> Tuple[Optional[int], str]:
    return (
        exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode"),
        str(exc.response.get("Error", {}).get("Code", "")),
    )


def _is_auth(status: Optional[int], code: str) -> bool:
    return status in (401, 403) or code in AUTH_CODES


def _batch_refused(status: Optional[int], code: str) -> bool:
    """A refusal of the request itself, not an outage (5xx but 501),
    throttling (429) or the credentials."""
    if _is_auth(status, code) or status == 429:
        return False
    return status == 501 or code == "NotImplemented" or (status is not None and 400 <= status < 500)


def object_key(collection_id: uuid.UUID, asset_id: uuid.UUID) -> str:
    return "c/{}/{}".format(collection_id, asset_id)


class Storage:
    def __init__(self, endpoint: str, bucket: str, access_key_id: str, secret_access_key: str):
        self.bucket = bucket
        # A session of its own, not boto3's default one (which also warns
        # about Python 3.9 at every client).
        self.client = boto3.session.Session().client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            config=Config(
                signature_version="s3v4",
                region_name="auto",  # R2's region
                s3={"addressing_style": "path"},
                # No checksum headers unless an operation needs one
                # (DeleteObjects still sends CRC32).
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                connect_timeout=3,
                read_timeout=10,
                retries={"max_attempts": 2, "mode": "standard"},
            ),
        )

    # --- local: no network ---------------------------------------------------

    def presign_put(self, key: str, content_type: str, byte_size: int) -> Tuple[str, Dict[str, str]]:
        """A PUT URL with the content type and length signed: R2 refuses
        any other type or size. Returns the URL and the headers to send."""
        url = self.client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type, "ContentLength": byte_size},
            ExpiresIn=int(PUT_TTL.total_seconds()),
        )
        return url, {"Content-Type": content_type, "Content-Length": str(byte_size)}

    def presign_get(self, key: str, ttl: dt.timedelta = GET_TTL) -> str:
        """A GET URL, 1 h unless `ttl` says otherwise (sharing_admin's are
        15 minutes, api #178)."""
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=int(ttl.total_seconds())
        )

    # --- network, in a thread ------------------------------------------------

    def _head(self, key: str) -> Optional[int]:
        try:
            return int(self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"])
        except ClientError as exc:
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status == 404:
                return None
            raise StorageError("HEAD answered {}".format(status)) from None
        except BotoCoreError as exc:
            raise StorageError(type(exc).__name__) from None

    async def head(self, key: str) -> Optional[int]:
        """The object's size, or None when there is none."""
        return await asyncio.to_thread(self._head, key)

    def _delete(self, keys: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
        try:
            answer = self.client.delete_objects(
                Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys], "Quiet": False}
            )
        except ClientError as exc:
            status, code = _error(exc)
            if _batch_refused(status, code):
                raise BatchRefused(code or str(status)) from None
            raise StorageError("DeleteObjects answered {} {}".format(status, code)) from None
        except BotoCoreError as exc:
            raise StorageError(type(exc).__name__) from None
        deleted = [item["Key"] for item in answer.get("Deleted", []) if "Key" in item]
        errors = {item["Key"]: item.get("Code", "") for item in answer.get("Errors", []) if "Key" in item}
        return deleted, errors

    async def delete(self, keys: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
        """Deletes up to DELETE_BATCH keys. Returns the keys R2 confirmed
        (a key with no object counts as deleted) and the refused ones with
        R2's code. BatchRefused when R2 refuses the call itself."""
        if len(keys) > DELETE_BATCH:
            raise ValueError("at most {} keys per DeleteObjects".format(DELETE_BATCH))
        return await asyncio.to_thread(self._delete, list(keys))

    def _delete_each(self, keys: Sequence[str]) -> Tuple[List[str], Dict[str, str], Optional[str]]:
        deleted: List[str] = []
        refused: Dict[str, str] = {}
        for key in keys:
            try:
                self.client.delete_object(Bucket=self.bucket, Key=key)  # 204, also with no object
            except ClientError as exc:
                status, code = _error(exc)
                if status == 404 or code in ("NoSuchKey", "NotFound"):
                    deleted.append(key)  # gone already
                elif _is_auth(status, code):
                    return deleted, refused, "DeleteObject answered {} {}".format(status, code)
                else:
                    refused[key] = code or str(status)
                continue
            except BotoCoreError as exc:
                return deleted, refused, type(exc).__name__
            deleted.append(key)
        return deleted, refused, None

    async def delete_each(self, keys: Sequence[str]) -> Tuple[List[str], Dict[str, str], Optional[str]]:
        """One DeleteObject per key, for a batch R2 refused. Returns the
        keys that are gone (deleted, or not there), the refused ones with
        R2's code, and why it stopped early (the credentials or the
        network: the rest would fail the same way), or None."""
        return await asyncio.to_thread(self._delete_each, list(keys))


def from_config() -> Optional[Storage]:
    settings = config.r2_settings()
    if settings is None:
        log.warning("shared file storage not configured: R2_* unset")
        return None
    return Storage(**settings)
