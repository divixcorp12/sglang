"""Packed FP4 (E2M1 with E8M0 scales) weights of the DFly draft experts."""

import msgspec
import torch


def decode_fp4_packed(
    weight_i8: torch.Tensor, scale_e8m0: torch.Tensor
) -> torch.Tensor:
    """Decode packed FP4 weights to a dense floating tensor.

    Args:
        weight_i8: int8 [..., out, in / 2]. Each byte is an unsigned bit pattern
            holding two E2M1 codes, the low nibble in the even column.
        scale_e8m0: uint8 [..., out, in / 32] raw E8M0 bytes, one per 32 input
            columns; a byte e multiplies its columns by 2 ** (e - 127).

    Returns:
        Floating [..., out, in].
    """
    raise NotImplementedError("decode_fp4_packed is not implemented")


class DFlyExpertBank(msgspec.Struct, frozen=True, kw_only=True):
    """The routed experts of one draft layer, kept packed on their device.

    Weights are uint8 [num_experts, out, in / 2] and scales are uint8
    [num_experts, out, in / 32]. w1 and w3 map hidden to intermediate, w2 maps
    intermediate to hidden.
    """

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w3: torch.Tensor
    w3_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    swiglu_limit: float

    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Weighted sum of each token's selected experts.

        An expert is w2(silu(min(w1 x, limit)) * clamp(w3 x, -limit, limit)).

        Args:
            x: [num_tokens, hidden].
            expert_ids: int64 [num_tokens, num_selected].
            weights: [num_tokens, num_selected], used as given.

        Returns:
            [num_tokens, hidden] in the dtype of x.
        """
        raise NotImplementedError("DFlyExpertBank.apply is not implemented")
