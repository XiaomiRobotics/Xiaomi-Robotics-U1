"""Exception types mapped to HTTP status codes by the API layer."""


class RequestError(ValueError):
    """Invalid client input (HTTP 400)."""


class BackendError(RuntimeError):
    """The U1 model backend failed or returned unusable output (HTTP 502)."""


class BackendUnavailable(BackendError):
    """The U1 model backend cannot be reached (HTTP 503)."""
