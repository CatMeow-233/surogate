"""Run the fused optimizer kernels on CPU tensors through Triton's interpreter.

Importing this module sets ``TRITON_INTERPRET=1`` for the rest of the test
process: Triton reads it both when a kernel is decorated and when it is
launched. Import it before anything imports ``triton_optim``. The experimental
tests compile nothing else with Triton (``compile_model`` tests run on the CPU,
where Inductor emits C++). ``triton`` is None when the package is missing
(CPU-only PyTorch from download.pytorch.org does not ship it).

Triton 3.6's interpreter turns a scalar kernel argument into a one-element
array and converts it with ``int()``, which NumPy 2.5 refuses for arrays that
are not zero-dimensional; a ``range`` over a scalar argument then fails. The
patch below converts the array's single element instead. It changes only the
interpreter, never compiled kernels.
"""

from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "1"

try:
    import triton
    import triton.runtime.interpreter as _interpreter
except ImportError:  # pragma: no cover
    triton = None
else:
    _original = _interpreter._patch_lang_tensor

    def _patch_lang_tensor(tensor, scope):
        _original(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.reshape(-1)[0]))

    _interpreter._patch_lang_tensor = _patch_lang_tensor
