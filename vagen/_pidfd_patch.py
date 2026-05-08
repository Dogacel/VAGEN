"""Allow same-UID processes to ptrace/pidfd_getfd this process.

Required on Modal and other rootless containers (Yama ptrace_scope=1, no
CAP_SYS_PTRACE) for SGLang's `update_weights_from_tensor` to work: the
SGLang scheduler subprocess receives a CUDA IPC tensor and calls
pidfd_getfd(2) on the sending (trainer) process's file descriptor. Without
PR_SET_PTRACER, that fails with `RuntimeError: pidfd_getfd: Operation not
permitted`.

This module is imported from vagen/__init__.py and verl/__init__.py, so
every process that loads either package (driver, Ray workers, FSDP workers
running training/rollout) opts in. The call is a no-op on systems where
ptrace_scope=0 or where prctl is unavailable.

Reference: https://github.com/verl-project/verl/issues/3377#issuecomment-3302723320
"""

import ctypes

# From <sys/prctl.h>
_PR_SET_PTRACER = 0x59616D61
_PR_SET_PTRACER_ANY = -1


def _set_ptracer_any() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return
    libc.prctl(_PR_SET_PTRACER, _PR_SET_PTRACER_ANY, 0, 0, 0)


_set_ptracer_any()
