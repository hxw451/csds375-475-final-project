"""Compare bfloat16 FlashAttention-2 output with PyTorch's math implementation."""

import json
import flash_attn
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


@torch.inference_mode()
def verify_kernel():
    """Check outputs with and without a causal mask against the same reference."""
    torch.manual_seed(375)
    q, k, v = (torch.randn(2, 512, 8, 128, device='cuda', dtype=torch.bfloat16)
               for _ in range(3))
    for causal in (False, True):
        actual = flash_attn.flash_attn_func(q, k, v, causal=causal)
        with sdpa_kernel(SDPBackend.MATH):
            reference = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                is_causal=causal,
            ).transpose(1, 2)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, reference, atol=0.01, rtol=0.02)
        yield str(causal), float((actual.float() - reference.float()).abs().max())


if __name__ == '__main__':
    print(json.dumps({
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'flash_attn': flash_attn.__version__,
        'gpu': torch.cuda.get_device_name(),
        'bf16_max_abs_difference': dict(verify_kernel()),
    }, indent=2))
