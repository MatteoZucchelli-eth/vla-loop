"""Step 0 (policy container): does PyTorch see the 5070 Ti and run bf16 + flash-attn?

    python scripts/step0_check_gpu.py
"""

import torch

print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available: check the nvidia runtime / driver"
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
free, total = torch.cuda.mem_get_info()
print(f"GPU: {name} | compute capability {cap} | {free / 2**30:.1f}/{total / 2**30:.1f} GiB free")
print("arch list in this torch build:", torch.cuda.get_arch_list())

x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
print("bf16 matmul OK:", tuple(y.shape))

try:
    import flash_attn

    print("flash_attn", flash_attn.__version__)
except Exception as e:  # noqa: BLE001
    print("flash_attn import FAILED:", e)
