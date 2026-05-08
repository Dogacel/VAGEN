# Known Issues & Fixes

## 1. B200 / RTX 6000 Pro: Attention backend error

When running on NVIDIA B200 or RTX 6000 Pro GPUs with sglang, the default attention backend may fail. Add the following flags to your training command:

```bash
+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer \
+actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=triton_attn
```

## 2. SGLang worker dies unexpectedly

If SGLang workers die with no clear error message, this is likely caused by a `uvicorn` compatibility issue. Pin `uvicorn` to a version below 0.41:

```bash
pip install "uvicorn<0.41"
```

## 3. `RuntimeError: pidfd_getfd: Operation not permitted` on Modal / rootless containers

When syncing weights from FSDP to SGLang, you may see:

```
File ".../torch/storage.py", line 1457, in _new_shared_cuda
    return torch.UntypedStorage._new_shared_cuda(*args, **kwargs)
RuntimeError: pidfd_getfd: Operation not permitted
```

Cause: PyTorch 2.8's CUDA IPC path uses `pidfd_getfd(2)` so the SGLang
scheduler subprocess can receive a file descriptor from the trainer process.
Under Yama in restricted mode (`kernel.yama.ptrace_scope=1`, the Modal
default) without `CAP_SYS_PTRACE`, that syscall is denied unless the target
process has explicitly opted in via `prctl(PR_SET_PTRACER, …)`.

VAGEN handles this by calling `prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)` at
import time from `vagen/__init__.py` and `verl/__init__.py`, which whitelists
any same-UID process to ptrace the trainer — satisfying `pidfd_getfd`'s check
without needing `CAP_SYS_PTRACE`. No script change is needed; just make sure
your training entry imports `vagen` (or `verl`) before any CUDA work happens,
which is already the case for `python -m vagen.main_ppo`.

If you write a custom entry that bypasses both packages, replicate the patch
yourself early in your script:

```python
import ctypes
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.prctl(0x59616D61, -1, 0, 0, 0)  # PR_SET_PTRACER, PR_SET_PTRACER_ANY
```

Reference: <https://github.com/verl-project/verl/issues/3377#issuecomment-3302723320>
