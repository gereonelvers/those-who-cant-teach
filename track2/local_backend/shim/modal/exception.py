"""Exception names of the Modal client that launchers may catch (local stand-in)."""

from ._runtime import LocalBackendError, RemoteError  # noqa: F401


class Error(Exception):
    pass


class NotFoundError(Error):
    pass


class InvalidError(Error):
    pass


class ExecutionError(Error):
    pass


class FunctionTimeoutError(Error, TimeoutError):
    pass


class OutputExpiredError(Error):
    pass
