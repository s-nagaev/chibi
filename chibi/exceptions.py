class GptException(Exception):
    def __init__(
        self,
        provider: str = "unknown",
        model: str = "unknown",
        detail: str = "Failed to receive response from the service",
    ) -> None:
        self.model = model
        self.provider = provider
        self.detail = detail

    def __str__(self) -> str:
        class_name = self.__class__.__name__
        return f"{class_name}(provider={self.provider!r}, model={self.model!r}, detail={self.detail!r})"

    def __repr__(self) -> str:
        return self.__str__()


class NoApiKeyProvidedError(GptException): ...


class NotAuthorizedError(GptException): ...


class ServiceRateLimitError(GptException): ...


class ServiceResponseError(GptException): ...


class SilentTurnError(ServiceResponseError):
    """A turn ended with nothing delivered where the contract demands an outcome.

    Raised by the turn-end validator (sub-task 4c) after the single bounded
    repair round-trip also ended in misuse. The loud failure is the terminal
    state of the mechanical-silence contract: a turn may never pass silently.
    """


class ContextLengthExceededError(GptException): ...


class NoResponseError(GptException): ...


class ServiceConnectionError(GptException): ...


class NoModelSelectedError(GptException): ...


class ModelNotAllowedError(GptException):
    """A model was requested that the operator's allowlist does not permit."""


class NoProviderSelectedError(GptException): ...


class NoAccountIDSetError(GptException): ...


class RecursionLimitExceeded(GptException):
    def __init__(
        self,
        exceeded_limit: int,
        provider: str = "unknown",
        model: str = "unknown",
        detail: str = "Failed to receive response from the service",
    ) -> None:
        self.model = model
        self.provider = provider
        self.detail = detail
        self.exceeded_limit = exceeded_limit


class MemoryException(Exception):
    """Base exception for long-term memory operations."""

    def __init__(self, detail: str = "Memory operation failed") -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(detail={self.detail!r})"

    def __repr__(self) -> str:
        return self.__str__()


class ChromaConnectionError(MemoryException):
    """Failed to connect to ChromaDB."""

    ...


class ChromaCollectionError(MemoryException):
    """Error accessing or creating a ChromaDB collection."""

    ...


class ChromaArchiveError(MemoryException):
    """Failed to archive messages to ChromaDB."""

    ...


class ChromaSearchError(MemoryException):
    """Failed to perform semantic search in ChromaDB."""

    ...


class StorageError(Exception):
    """Storage is not configured or not accessible."""

    def __init__(self, detail: str = "Storage is not configured. Run /setup or check CHIBI_STORAGE_PATH.") -> None:
        self.detail = detail
        super().__init__(detail)


class ConfigurationError(Exception):
    """Chibi is not fully configured."""

    def __init__(
        self, detail: str = "Chibi is not fully configured. Run /setup, then verify storage and provider settings."
    ) -> None:
        self.detail = detail
        super().__init__(detail)


class SchedulerJobError(Exception):
    """Invalid job definition passed to the scheduler."""

    def __init__(self, detail: str = "Invalid scheduled job definition") -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(detail={self.detail!r})"

    def __repr__(self) -> str:
        return self.__str__()


class AttachmentValidationError(ValueError):
    """An upload or attachment failed validation (path, size, mime or count)."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(detail={self.detail!r})"

    def __repr__(self) -> str:
        return self.__str__()
