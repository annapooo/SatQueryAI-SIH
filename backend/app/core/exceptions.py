from typing import Any, Optional, Dict


class SatQueryException(Exception):
    """Base exception class for SatQuery AI errors."""
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ToolExecutionError(SatQueryException):
    """Raised when specialist tool execution fails."""
    pass


class ValidationError(SatQueryException):
    """Raised when input validation fails."""
    pass


class ModelNotFoundError(SatQueryException):
    """Raised when requested model is not found in registry."""
    pass
