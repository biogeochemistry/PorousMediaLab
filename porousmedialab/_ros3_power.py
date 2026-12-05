"""General binary64 power for the generated Numba kernels."""

from llvmlite import ir
from numba.core import cgutils, types
from numba.extending import intrinsic


@intrinsic
def _npow(typingctx, base, exponent):
    """Use scalar libm ``pow``, matching NumPy's scalar power loop.

    Vectorized paths such as AVX-512 SVML can round differently.
    """
    if base != types.float64 or exponent != types.float64:
        return None

    def codegen(context, builder, signature, args):
        double = ir.DoubleType()
        power = cgutils.get_or_insert_function(
            builder.module, ir.FunctionType(double, [double, double]), 'pow')
        # The declaration makes LLVM preserve the call even for constant operands.
        power.attributes.add('nobuiltin')
        return builder.call(power, args)

    return types.float64(types.float64, types.float64), codegen
