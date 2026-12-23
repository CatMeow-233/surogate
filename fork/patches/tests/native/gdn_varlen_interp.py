"""Ledger topic T102 (test support): fixes to the Triton interpreter that gdn_varlen_oracle.py needs on CPU.

Triton 3.6's interpreter stores BF16 as uint16 and computes on that storage in tl.dot, in element-wise operators and
in sum/cumsum, and converts scalars with int() on one-element arrays (NumPy >= 2.5 refuses). install() replaces those
paths with FP32 evaluation rounded to BF16 (round to nearest even) and a scalar read of the single element. Only the
interpreter's arithmetic changes; both paths under test run on the same patched interpreter.
"""


def install():
    import triton.runtime.interpreter as _interp

    # The interpreter converts a scalar (a one-element array) with int(array), which NumPy >= 2.5 refuses for arrays of
    # one dimension (solve_tril's range(2, min(16, T - i_t * BT)) hits it). Same value, taken from the single element.
    _patch_tensor = _interp._patch_lang_tensor

    def _patch_lang_tensor(tensor, scope):
        _patch_tensor(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.reshape(-1)[0]))

    _interp._patch_lang_tensor = _patch_lang_tensor

    # The interpreter stores BF16 as uint16 and its tl.dot multiplies those integers (it widens only 8-bit floats).
    # Widen BF16 operands to FP32 (exact) first. The accumulation order is NumPy's, not the tensor cores': the bit
    # comparison is between two runs of the same interpreter, and the FP64 reference bounds the error.
    _create_dot = _interp.InterpreterBuilder.create_dot

    def _create_dot_bf16(self, a, b, d, input_precision, max_num_imprecise_acc):
        import numpy as np
        import triton.language as tl

        def widen(h):
            if h.dtype.scalar == tl.bfloat16:
                data = (h.data.astype(np.uint32) << 16).view(np.float32)
                return _interp.TensorHandle(data, tl.float32)
            return h

        return _create_dot(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    _interp.InterpreterBuilder.create_dot = _create_dot_bf16

    # Its element-wise operators on BF16 also run on the uint16 storage (b_v * b_b[:, None] in wy_fwd, for example).
    # Evaluate them in FP32 and round the result to BF16 (round to nearest even), the value the hardware's BF16
    # multiply produces; comparisons keep their boolean result.
    def _bf16_widen(data):
        import numpy as np

        return (data.astype(np.uint32) << 16).view(np.float32)

    def _bf16_narrow(data):
        import numpy as np

        bits = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
        rounded = (bits + (((bits >> 16) & 1) + 0x7FFF)) >> 16
        rounded = np.where(np.isnan(data), 0x7FC0, rounded)
        return rounded.astype(np.uint16)

    def _bf16_aware(original, arity):
        import numpy as np
        import triton.language as tl

        def wrapped(self, *handles_and_op):
            handles, op = handles_and_op[:arity], handles_and_op[arity:]
            if not any(h.dtype.scalar == tl.bfloat16 for h in handles):
                return original(self, *handles_and_op)
            data = [_bf16_widen(h.data) if h.dtype.scalar == tl.bfloat16 else h.data for h in handles]
            out = op[0](*data)
            if out.dtype == np.bool_:
                return _interp.TensorHandle(out, tl.int1)
            return _interp.TensorHandle(_bf16_narrow(out.astype(np.float32)), tl.bfloat16)

        return wrapped

    _interp.InterpreterBuilder.binary_op = _bf16_aware(_interp.InterpreterBuilder.binary_op, 2)
    _interp.InterpreterBuilder.unary_op = _bf16_aware(_interp.InterpreterBuilder.unary_op, 1)
    _interp.InterpreterBuilder.ternary_op = _bf16_aware(_interp.InterpreterBuilder.ternary_op, 3)

    # And its sum and cumsum (tl.sum(b_h * b_dh_v) in dqkwg reduces BF16): summed in FP32, rounded once to BF16.
    def _bf16_reduction(original):
        import numpy as np
        import triton.language as tl

        def wrapped(self, input):
            if input.dtype.scalar != tl.bfloat16:
                return original(self, input)
            wide_type = tl.block_type(tl.float32, list(input.shape)) if input.shape else tl.float32
            widened = tl.core.tensor(_interp.TensorHandle(_bf16_widen(input.handle.data), tl.float32), wide_type)
            out = original(self, widened)
            outs = out if isinstance(out, list) else [out]
            for t in outs:
                t.handle = _interp.TensorHandle(_bf16_narrow(np.asarray(t.handle.data, dtype=np.float32)), tl.bfloat16)
                t.type = tl.block_type(tl.bfloat16, list(t.shape)) if t.shape else tl.bfloat16
            return out

        return wrapped

    _interp.ReduceOps.sum = _bf16_reduction(_interp.ReduceOps.sum)
    _interp.ScanOps.cumsum = _bf16_reduction(_interp.ScanOps.cumsum)
