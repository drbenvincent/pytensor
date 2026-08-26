"""LaTeX printer for PyTensor graphs.

`latex_pprint` renders symbolic expressions as LaTeX strings, reusing the
precedence-aware printer infrastructure of :mod:`pytensor.printing`.
Ops without a dedicated registration degrade gracefully to
``\\operatorname{opname}(args)``.
"""

import re

from pytensor.graph.basic import Constant
from pytensor.printing import (
    FunctionPrinter,
    IgnorePrinter,
    OperatorPrinter,
    PatternPrinter,
    PPrinter,
    Printer,
    constant_printer,
    set_precedence,
)
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.math import (
    Dot,
    Max,
    Min,
    Prod,
    Sum,
    abs,
    add,
    arccos,
    arcsin,
    arctan,
    cos,
    cosh,
    erf,
    erfc,
    exp,
    int_div,
    log,
    mod,
    mul,
    neg,
    pow,
    sin,
    sinh,
    sqrt,
    sub,
    tan,
    tanh,
    true_div,
)
from pytensor.tensor.subtensor import AdvancedSubtensor, Subtensor


_greek_names = {
    "alpha": r"\alpha",
    "beta": r"\beta",
    "gamma": r"\gamma",
    "delta": r"\delta",
    "epsilon": r"\epsilon",
    "zeta": r"\zeta",
    "eta": r"\eta",
    "theta": r"\theta",
    "iota": r"\iota",
    "kappa": r"\kappa",
    "lambda": r"\lambda",
    "mu": r"\mu",
    "nu": r"\nu",
    "xi": r"\xi",
    "rho": r"\rho",
    "sigma": r"\sigma",
    "tau": r"\tau",
    "phi": r"\phi",
    "chi": r"\chi",
    "psi": r"\psi",
    "omega": r"\omega",
}

_safe_identifier = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

_latex_escapes = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "^": r"\^",
        "~": r"\textasciitilde{}",
    }
)


def latex_escape_name(name: str) -> str:
    r"""Escape a variable name for use in a LaTeX expression.

    Greek-letter names are normalized to their LaTeX commands (e.g.
    ``"beta" -> "\\beta"``). Names that are already safe LaTeX identifiers
    are returned unchanged. Anything else is escaped inside ``\text{}``.
    """
    if name in _greek_names:
        return _greek_names[name]
    if _safe_identifier.match(name):
        return name
    return r"\text{" + name.translate(_latex_escapes) + "}"


def _op_latex_name(op) -> str:
    """Return a LaTeX-safe name for an op (constructor props stripped)."""
    return re.sub(r"\{.*\}.*$", "", str(op))


class LatexLeafPrinter(Printer):
    """Print a leaf `Variable` using its (escaped) name."""

    def process(self, output, pstate):
        if output in pstate.memo:
            return pstate.memo[output]
        if output.name is not None:
            r = latex_escape_name(output.name)
        else:
            r = str(output)
        pstate.memo[output] = r
        return r


latex_leaf_printer = LatexLeafPrinter()


class LatexDefaultPrinter(Printer):
    """Fallback printer: leaves by name, ops as ``\\operatorname{name}(args)``."""

    def process(self, output, pstate):
        if output in pstate.memo:
            return pstate.memo[output]
        pprinter = pstate.pprinter
        node = output.owner
        if node is None:
            r = latex_leaf_printer.process(output, pstate)
        else:
            with set_precedence(pstate):
                args = ", ".join(
                    pprinter.process(input, pstate) for input in node.inputs
                )
            r = f"\\operatorname{{{_op_latex_name(node.op)}}}({args})"
        pstate.memo[output] = r
        return r


class LatexReductionPrinter(Printer):
    """Print a reduction as ``symbol x`` or ``symbol_{axis} x``."""

    def __init__(self, symbol: str):
        self.symbol = symbol

    def process(self, output, pstate):
        if output in pstate.memo:
            return pstate.memo[output]
        node = output.owner
        axis = getattr(node.op, "axis", None)
        with set_precedence(pstate):
            x = pstate.pprinter.process(node.inputs[0], pstate)
        if axis is None:
            r = f"{self.symbol} {x}"
        elif isinstance(axis, int):
            r = f"{self.symbol}_{{{axis}}} {x}"
        else:
            axis_str = ", ".join(str(a) for a in axis)
            r = f"{self.symbol}_{{{axis_str}}} {x}"
        pstate.memo[output] = r
        return r


class LatexSubtensorPrinter(Printer):
    """Print ``X[idxs]`` as ``X_{[idxs]}``, e.g. ``M_{[:,\\,0]}``."""

    def process(self, r, pstate):
        return self._process(r.owner.op.idx_list, r.owner.inputs, pstate)

    def _process(self, idxs, op_inputs, pstate):
        inputs = list(op_inputs)
        input = inputs.pop(0)
        sidxs = []

        def process_slice_component(comp):
            """Process a slice component, returning string representation."""
            if comp is None:
                return ""
            elif isinstance(comp, int):
                with set_precedence(pstate):
                    return pstate.pprinter.process(inputs.pop(0), pstate)
            else:
                return str(comp)

        for entry in idxs:
            if isinstance(entry, int):
                with set_precedence(pstate):
                    sidxs.append(pstate.pprinter.process(inputs.pop(0), pstate))
            elif isinstance(entry, slice):
                msg1 = process_slice_component(entry.start)
                msg2 = process_slice_component(entry.stop)
                msg3 = (
                    f":{process_slice_component(entry.step)}"
                    if entry.step is not None
                    else ""
                )
                sidxs.append(f"{msg1}:{msg2}{msg3}")

        with set_precedence(pstate, 1000):
            sub = pstate.pprinter.process(input, pstate)
        return f"{sub}_{{[{',\\,'.join(sidxs)}]}}"


def _is_matmul(pstate, r):
    owner = r.owner
    return (
        owner is not None
        and isinstance(owner.op, Blockwise)
        and isinstance(owner.op.core_op, Dot)
    )


latex_pprint = PPrinter()

# The fallback is registered first so that it is checked last (conditions are
# checked in reverse registration order); it also renders leaf variables.
latex_pprint.assign(lambda pstate, r: True, LatexDefaultPrinter())
latex_pprint.assign(lambda pstate, r: isinstance(r, Constant), constant_printer)
latex_pprint.named_leaf_printer = latex_leaf_printer

# Arithmetic
latex_pprint.assign(add, OperatorPrinter("+", -2, "either"))
latex_pprint.assign(mul, OperatorPrinter(r"\cdot", -1, "either"))
latex_pprint.assign(sub, OperatorPrinter("-", -2, "left"))
latex_pprint.assign(neg, OperatorPrinter("-", 0, "either"))
latex_pprint.assign(true_div, PatternPrinter(r"\frac{%(0)s}{%(1)s}"))
latex_pprint.assign(int_div, PatternPrinter(r"\lfloor\frac{%(0)s}{%(1)s}\rfloor"))
latex_pprint.assign(pow, PatternPrinter(r"{%(0)s}^{%(1)s}"))
latex_pprint.assign(mod, OperatorPrinter(r"\bmod", -1, "left"))
latex_pprint.assign(abs, PatternPrinter(r"\left\vert %(0)s \right\vert"))

# Products and reductions
latex_pprint.assign(Dot, OperatorPrinter(r"\cdot", -1, "left"))
latex_pprint.assign(_is_matmul, OperatorPrinter(r"\cdot", -1, "either"))
latex_pprint.assign(Sum, LatexReductionPrinter(r"\sum"))
latex_pprint.assign(Prod, LatexReductionPrinter(r"\prod"))
latex_pprint.assign(Max, LatexReductionPrinter(r"\max"))
latex_pprint.assign(Min, LatexReductionPrinter(r"\min"))

# Common functions
latex_pprint.assign(exp, FunctionPrinter([r"\exp"]))
latex_pprint.assign(log, FunctionPrinter([r"\log"]))
latex_pprint.assign(sqrt, PatternPrinter(r"\sqrt{%(0)s}"))
latex_pprint.assign(sin, FunctionPrinter([r"\sin"]))
latex_pprint.assign(cos, FunctionPrinter([r"\cos"]))
latex_pprint.assign(tan, FunctionPrinter([r"\tan"]))
latex_pprint.assign(arcsin, FunctionPrinter([r"\arcsin"]))
latex_pprint.assign(arccos, FunctionPrinter([r"\arccos"]))
latex_pprint.assign(arctan, FunctionPrinter([r"\arctan"]))
latex_pprint.assign(sinh, FunctionPrinter([r"\sinh"]))
latex_pprint.assign(cosh, FunctionPrinter([r"\cosh"]))
latex_pprint.assign(tanh, FunctionPrinter([r"\tanh"]))
latex_pprint.assign(erf, FunctionPrinter([r"\operatorname{erf}"]))
latex_pprint.assign(erfc, FunctionPrinter([r"\operatorname{erfc}"]))

# Structural ops
latex_pprint.assign(DimShuffle, IgnorePrinter())
latex_pprint.assign(Subtensor, LatexSubtensorPrinter())
latex_pprint.assign(AdvancedSubtensor, LatexSubtensorPrinter())
