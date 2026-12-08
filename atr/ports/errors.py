"""Errors that adapters report to the pipeline and the API."""

from __future__ import annotations


class InputError(ValueError):
    """The input cannot be processed (unknown format, corrupted or encrypted file)."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class DependencyError(RuntimeError):
    """A model service (layout, recognition) is unavailable. The job can be retried."""

    def __init__(self, service: str, detail: str) -> None:
        super().__init__(f"{service}: {detail}")
        self.service = service
        self.detail = detail


class ProcessingError(RuntimeError):
    """Permanent processing failure (the model rejected the input, the output is incomplete). Retrying will not help."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def classify_http_error(service: str, url: str, exc: Exception) -> Exception:
    """httpx error → DependencyError (transient: connection, timeout, 5xx, 429) or
    ProcessingError (permanent: other 4xx, the service rejected the input)."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code < 500 and code not in (408, 429):
            body = exc.response.text[:300]
            return ProcessingError(f"{service}_rejected", f"HTTP {code} from {url}: {body}")
    return DependencyError(service, f"{url}: {exc}")
