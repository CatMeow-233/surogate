# Fork-owned (ledger T102, T103). The switch SUROGATE_GDN_VARLEN=1 and its two Python hooks.
#
# T102: compile_jit_kernels (surogate/kernels/jit_compile.py) also compiles the varlen gated delta rule kernels
#       (surogate/_fork/gdn_varlen_kernels.py) when the switch is set, from the per-document manifests it just
#       produced, so the native op (fork/native/src/gdn_varlen.cpp) runs packed documents one launch per stage.
# T103: cuda_graphs_for_gated_delta_rule (surogate/train/row_packing.py) keeps CUDA graphs on for packed runs when
#       SUROGATE_GDN_VARLEN=1 and SUROGATE_GDN_VARLEN_GRAPHS=1 are both set AND the compiled extension has the varlen
#       plan (FORK_GDN_VARLEN), because the plan reads the document layout from the device and replays for any layout
#       within the captured document count. A second variable, because the varlen plan alone is bit-identical to
#       upstream's eager per-document path, while graphs change how the whole step runs (the full-step capture, the
#       attention's cap-and-pad geometry of T17/T18), which is not yet shown to give the same bits.
#
# Without the switches both hooks return what upstream does. This module imports no Triton or torch at import time.

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SWITCH = "SUROGATE_GDN_VARLEN"
GRAPHS_SWITCH = "SUROGATE_GDN_VARLEN_GRAPHS"


def enabled() -> bool:
    """SUROGATE_GDN_VARLEN=1 exactly; any other value (or unset) is upstream's per-document path."""
    return os.environ.get(SWITCH) == "1"


def extension_has_varlen() -> bool:
    try:
        from surogate import _surogate
    except ImportError:
        return False
    return bool(getattr(_surogate, "FORK_GDN_VARLEN", False))


def keeps_graphs_for_packing() -> bool:
    """T103: packed documents may keep CUDA graphs (full-step capture) on a Gated DeltaNet model."""
    return enabled() and os.environ.get(GRAPHS_SWITCH) == "1" and extension_has_varlen()


GRAPHS_KEPT_MESSAGE = (
    "SUROGATE_GDN_VARLEN=1 and SUROGATE_GDN_VARLEN_GRAPHS=1: packed documents run the Gated DeltaNet layers through "
    "the varlen plan, which reads the document layout from the device, so CUDA graphs stay on for this packed run "
    "(unset SUROGATE_GDN_VARLEN_GRAPHS to train eagerly as upstream does)."
)


def compile_if_enabled(per_doc_manifests: dict[str, str], H: int, K: int, V: int, sm: int) -> dict[str, str]:
    """T102: the gdr_vl_* manifests, compiled (with caching) when the switch is set; {} otherwise."""
    if not enabled():
        return {}
    import triton

    from surogate.kernels.cache import KernelCache

    from . import gdn_varlen_kernels

    root = Path(__file__).resolve().parents[1] / "kernels"
    configs = hashlib.sha256()
    for name in sorted(per_doc_manifests):
        meta = json.loads(Path(per_doc_manifests[name]).read_text())
        meta.pop("cubin", None)
        configs.update(json.dumps(meta, sort_keys=True).encode())
    return KernelCache().get_or_compile(
        name="gdn_varlen",
        src_files=[Path(gdn_varlen_kernels.__file__), root / "triton" / "gated_delta_rule.py", root / "compiler.py"],
        dims={"H": H, "K": K, "V": V, "per_doc": configs.hexdigest()[:16], "triton": triton.__version__},
        sm=sm,
        compile_fn=lambda output_dir: gdn_varlen_kernels.compile_gdn_varlen(per_doc_manifests, output_dir, sm),
    )
