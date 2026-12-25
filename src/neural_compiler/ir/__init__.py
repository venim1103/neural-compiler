"""P4 research track: R1 typed surface DSL -> WAT compiler and R2 constrained decoding."""

from .constraints import (
    AllowedTokenSetConstraint,
    CompositeLogitConstraint,
    DslGrammarConstraint,
    PrefixSequenceConstraint,
    ToolCallSyntaxConstraint,
    WatLexicalConstraint,
)
from .dsl import (
    DSL_INTRINSICS,
    DSLCompileError,
    compile_dsl_to_wat,
    run_dsl,
)
from .gbnf import (
    export_dsl_gbnf,
    export_tool_call_gbnf,
    validate_gbnf_syntax,
)

__all__ = [
    "AllowedTokenSetConstraint",
    "CompositeLogitConstraint",
    "DSLCompileError",
    "DSL_INTRINSICS",
    "DslGrammarConstraint",
    "PrefixSequenceConstraint",
    "ToolCallSyntaxConstraint",
    "WatLexicalConstraint",
    "compile_dsl_to_wat",
    "export_dsl_gbnf",
    "export_tool_call_gbnf",
    "run_dsl",
    "validate_gbnf_syntax",
]
