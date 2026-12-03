"""Shared HTTP error type used across the gateway.

Raising GatewayHTTPError anywhere in request handling produces a clean,
OpenAI-style JSON error body instead of an unhandled 500.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


class GatewayHTTPError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        err_type: str = "gateway_error",
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.err_type = err_type
        self.code = code

    def to_payload(self) -> Dict[str, Any]:
        err: Dict[str, Any] = {
            "message": self.message,
            "type": self.err_type,
            "param": None,
            "code": self.code if self.code is not None else (str(self.status_code)),
        }
        return {"error": err}


def unauthorized(message: str = "Missing or invalid API key.") -> GatewayHTTPError:
    return GatewayHTTPError(401, message, err_type="invalid_request_error", code="invalid_api_key")


def not_found(message: str, code: str = "not_found") -> GatewayHTTPError:
    return GatewayHTTPError(404, message, err_type="invalid_request_error", code=code)


def conflict(message: str, code: str = "conflict") -> GatewayHTTPError:
    return GatewayHTTPError(409, message, err_type="invalid_request_error", code=code)


def runtime_failure(message: str) -> GatewayHTTPError:
    return GatewayHTTPError(503, message, err_type="server_error", code="model_load_failed")


def upstream(message: str) -> GatewayHTTPError:
    return GatewayHTTPError(502, message, err_type="upstream_error", code="upstream_error")
