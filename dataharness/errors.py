"""Exceptions that are safe to show to a user of the harness."""


class DataHarnessError(RuntimeError):
    """Base class for expected harness failures."""


class ConfigError(DataHarnessError):
    """Raised when required configuration is missing or invalid."""


class DataLoadError(DataHarnessError):
    """Raised when a CSV file cannot be loaded as a table."""


class ToolExecutionError(DataHarnessError):
    """Raised by a tool when the requested operation cannot be completed."""
