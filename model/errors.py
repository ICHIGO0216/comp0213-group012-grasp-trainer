"""Errors the controller can show directly to the user."""


class AppError(Exception):
    """Base class for errors with a user-facing message."""


class AuthError(AppError):
    """Invalid login details or insufficient permissions."""


class ValidationError(AppError):
    """Invalid input or too few samples for the requested task."""


class SimulationError(AppError):
    """A simulation could not start or finish."""
