"""Opt-in RunPod REST v2 field checks. No monetary values leave this module."""

import json
import math
import os
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from runpod_ci_broker.provider import API, NoRedirect, bounded_body


def _check(url: str, fields: tuple[str, ...], key: str) -> str:
    try:
        request = Request(url, headers={"Authorization": "Bearer " + key}, method="GET")
        deadline = time.monotonic() + 10
        with build_opener(NoRedirect).open(request, timeout=10) as response:
            data = json.loads(bounded_body(response, 64_000, deadline))
        if not isinstance(data, dict) or data.get("errors") or data.get("error"):
            return "invalid_response"
        value = data
        for field in fields:
            value = value[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return "invalid_response"
    except HTTPError as exc:
        exc.close()
        return {401: "authentication_failed", 403: "permission_denied"}.get(exc.code, "read_failed")
    except (KeyError, ValueError, TypeError, OverflowError):
        return "invalid_response"
    except (OSError, HTTPException):
        return "read_failed"
    return "verified"


def account_checks() -> dict[str, str]:
    """Observe read permissions and response shapes independently of the course ledger."""
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        return {"account:read": "credentials_missing", "billing:read": "credentials_missing"}
    return {
        "account:read": _check(API + "/account/limits", ("spendRate", "current"), key),
        "billing:read": _check(API + "/billing/balance", ("balanceAmount",), key),
    }
