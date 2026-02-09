"""
PRDE Custom Exceptions
Phase 5

All custom exceptions for the PRDE system.
"""


class PRDEError(Exception):
    """Base exception for all PRDE errors."""
    pass


class DecisionCompilationError(PRDEError):
    """
    Raised when a user query cannot be compiled into a valid DecisionContext.
    
    This is NOT a recoverable error.
    If this is raised, the input is fundamentally ambiguous or malformed.
    """
    pass


class WorldGenerationError(PRDEError):
    """
    Raised when world models cannot be generated from a DecisionContext.
    
    This indicates a failure in the world generation pipeline.
    """
    pass


class AgentExecutionError(PRDEError):
    """
    Raised when a GeminiAgent fails during execution.
    
    This could be due to initialization failure or argument generation failure.
    """
    pass


class DebateExecutionError(PRDEError):
    """
    Raised when the debate engine fails during execution.
    
    This could be due to QBAF, SPRT, or agent coordination failure.
    """
    pass


class PRDEExecutionError(PRDEError):
    """
    Raised for general orchestrator execution failures.
    
    This is the catch-all for errors in the PRDE pipeline.
    """
    pass


class ValidationError(PRDEError):
    """Raised when a value fails validation."""
    pass


class SchemaError(PRDEError):
    """Raised when output does not match required schema."""
    pass
