"""Pick the fastest attention kernel that actually works on this box and record it.

Order: flash_attention_2 (flash-attn package) -> kernels-community/flash-attn2 (prebuilt
kernel from the Hugging Face hub, no compile) -> sdpa. Writes the winner to .attn_impl.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def main() -> None:
    model = sys.argv[1]
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ".attn_impl")
    choice = "sdpa"
    if torch.cuda.is_available():
        for impl in ("flash_attention_2", "kernels-community/flash-attn2"):
            try:
                m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation=impl).cuda()
                x = torch.randint(0, 1000, (2, 256), device="cuda")
                m(input_ids=x, labels=x).loss.backward()
                choice = impl
                del m
                break
            except Exception as e:
                print(f"[check_attn] {impl} unavailable: {type(e).__name__}: {str(e)[:200]}")
    out.write_text(choice)
    print(f"[check_attn] using attention implementation: {choice}")


if __name__ == "__main__":
    main()
