"""Packed FP4 (E2M1 with E8M0 scales) weights of the DFly draft experts."""

import msgspec
import torch
import torch.nn.functional as F

# OCP E2M1: bit 3 is the sign, bits 0..2 index the magnitude.
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_VALUES = _E2M1_MAGNITUDES + tuple(-value for value in _E2M1_MAGNITUDES)
_E8M0_EXPONENT_BIAS = 127
_COLUMNS_PER_SCALE = 32


def decode_fp4_packed(
    weight_i8: torch.Tensor, scale_e8m0: torch.Tensor
) -> torch.Tensor:
    """Decode packed FP4 weights to a dense floating tensor.

    Args:
        weight_i8: int8 or uint8 [..., out, in / 2]. Each byte is an unsigned bit
            pattern holding two E2M1 codes, the low nibble in the even column.
        scale_e8m0: uint8 [..., out, in / 32] raw E8M0 bytes, one per 32 input
            columns; a byte e multiplies its columns by 2 ** (e - 127).

    Returns:
        float32 [..., out, in].
    """
    packed = weight_i8.view(torch.uint8)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    scales = torch.ldexp(
        table.new_ones(()), scale_e8m0.to(torch.int32) - _E8M0_EXPONENT_BIAS
    )
    blocks = table[codes.long()].unflatten(-1, (-1, _COLUMNS_PER_SCALE))
    return (blocks * scales.unsqueeze(-1)).flatten(-2)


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
        Each selected expert is decoded once per call and then discarded.

        Args:
            x: [num_tokens, hidden].
            expert_ids: int64 [num_tokens, num_selected].
            weights: [num_tokens, num_selected], used as given.

        Returns:
            [num_tokens, hidden] in the dtype of x.
        """
        hidden = x.float()
        out = torch.zeros_like(hidden)
        for expert in expert_ids.unique().tolist():
            tokens, slots = (expert_ids == expert).nonzero(as_tuple=True)
            w1 = decode_fp4_packed(self.w1[expert], self.w1_scale[expert])
            w3 = decode_fp4_packed(self.w3[expert], self.w3_scale[expert])
            w2 = decode_fp4_packed(self.w2[expert], self.w2_scale[expert])
            inputs = hidden[tokens]
            gate = F.silu((inputs @ w1.T).clamp(max=self.swiglu_limit))
            value = (inputs @ w3.T).clamp(-self.swiglu_limit, self.swiglu_limit)
            expert_out = (gate * value) @ w2.T
            out.index_add_(
                0, tokens, expert_out * weights[tokens, slots, None].float()
            )
        return out.to(x.dtype)
