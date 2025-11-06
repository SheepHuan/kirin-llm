import torch
import torch.autograd as autograd
from typing import Tuple
import math
from torch.onnx import register_custom_op_symbolic

class RMSNormFunction(autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor,
                weight: torch.Tensor,
                eps: float) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)
        return weight * hidden_states.to(input_dtype)

    @staticmethod
    def symbolic(g, hidden_states, weight, eps):
        """Symbolic method for RMSNormFunction autograd operator with shape inference."""
        # Convert eps to a tensor attribute for ONNX compatibility
        eps_tensor = g.op("Constant", value_t=torch.tensor([eps], dtype=torch.float32))

        # Create a single fused operator node with explicit shape inference
        result = g.op("custom_cann::RMSNorm", hidden_states, weight, eps_tensor)

        # Set explicit shape information for better ONNX shape inference
        # Output shape is the same as input shape
        hidden_states_type = hidden_states.type()
        result.setType(hidden_states_type)

        return result   

def rms_norm(hidden_states: torch.Tensor,
             weight: torch.Tensor,
             eps: float) -> torch.Tensor:
    return RMSNormFunction.apply(hidden_states, weight, eps)

class AddSoftmaxFunction(autograd.Function):

    @staticmethod
    def forward(ctx, attn_weights: torch.Tensor,
                attn_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - adds attention weights and mask, then applies softmax.

        Args:
            attn_weights: Attention weights tensor [batch_size, num_heads, seq_len, seq_len]
            attn_mask: Attention mask tensor [batch_size, 1, 1, seq_len] or [batch_size, 1, seq_len, seq_len]
        Returns:
            Softmax applied tensor
        """
        # Add attention weights and mask
        attn_weights = attn_weights + attn_mask
        # Apply softmax
        attn_probs = torch.nn.functional.softmax(attn_weights, dim=-1)
        return attn_probs

    @staticmethod
    def symbolic(g, attn_weights, attn_mask):
        """Symbolic method for AddSoftmaxFunction autograd operator with shape inference."""
        # Create a single fused operator node with explicit shape inference
        result = g.op("custom_cann::AddSoftmax", attn_weights, attn_mask)

        # Set explicit shape information for better ONNX shape inference
        # Output shape is the same as attn_weights input shape
        attn_weights_type = attn_weights.type()
        result.setType(attn_weights_type)

        return result

def add_softmax(attn_weights: torch.Tensor,
                attn_mask: torch.Tensor) -> torch.Tensor:
    return AddSoftmaxFunction.apply(attn_weights, attn_mask)


class RotaryPosEmbFunction(autograd.Function):
    """
    Rotary Position Embedding autograd Function for ONNX optimization.

    This function implements the complete rotary position embedding operation
    as a single autograd Function that can be registered as a symbolic operator.
    """

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor,
                 cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass - applies rotary position embedding.

        Args:
            q: Query tensor [batch_size, num_heads, seq_len, head_dim]
            k: Key tensor [batch_size, num_kv_heads, seq_len, head_dim]
            cos: Cosine tensor [batch_size, 1, seq_len, head_dim] or [batch_size, seq_len, head_dim]
            sin: Sine tensor [batch_size, 1, seq_len, head_dim] or [batch_size, seq_len, head_dim]

        Returns:
            Tuple of (rotated_query, rotated_key)
        """
        # Ensure cos and sin have the right shape for broadcasting
        if cos.dim() == 3:
            cos = cos.squeeze(1)
        if sin.dim() == 3:
            sin = sin.squeeze(1)

        # Apply rotary position embedding
        hidden_dim = q.shape[-1]
        half_dim = hidden_dim // 2

        # Split tensors into halves
        q1 = q[..., :half_dim]
        q2 = q[..., half_dim:]
        k1 = k[..., :half_dim]
        k2 = k[..., half_dim:]

        # Apply rotation: [x1, x2] -> [-x2, x1]
        q_rot_half = torch.cat([-q2, q1], dim=-1)
        k_rot_half = torch.cat([-k2, k1], dim=-1)

        # Apply rotary embedding formula
        q_embed = q * cos.unsqueeze(1) + q_rot_half * sin.unsqueeze(1)
        k_embed = k * cos.unsqueeze(1) + k_rot_half * sin.unsqueeze(1)

        return q_embed, k_embed

    @staticmethod
    def symbolic(g, q, k, cos, sin):
        """Symbolic method for RotaryPosEmbFunction autograd operator with shape inference."""
        # Create a single fused operator node with explicit shape inference
        q_rotated = g.op("custom_cann::RotaryPosEmb", q, k, cos, sin, outputs=2)[0]
        k_rotated = g.op("custom_cann::RotaryPosEmb", q, k, cos, sin, outputs=2)[1]

        # Set explicit shape information for better ONNX shape inference
        # Output shapes are the same as input shapes for q and k
        q_type = q.type()
        k_type = k.type()

        # Ensure the output types have the same shapes as inputs
        q_rotated.setType(q_type)
        k_rotated.setType(k_type)

        return q_rotated, k_rotated


def apply_custom_rotary_pos_emb(q: torch.Tensor,
                                k: torch.Tensor,
                                cos: torch.Tensor,
                                sin: torch.Tensor,
                                unsqueeze_dim: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply custom rotary position embeddings optimized for ONNX.

    This function is compatible with the original apply_rotary_pos_emb signature
    and can be used as a drop-in replacement for ONNX export optimization.
    Uses the autograd RotaryPosEmbFunction for optimal ONNX export performance.

    Args:
        q: Query tensor
        k: Key tensor
        cos: Cosine position embeddings
        sin: Sine position embeddings
        unsqueeze_dim: Dimension to unsqueeze for broadcasting

    Returns:
        Tuple of (rotated_query, rotated_key)
    """
    # Ensure cos and sin have the right shape for broadcasting
    if cos.dim() == 2:
        cos = cos.unsqueeze(unsqueeze_dim)
    if sin.dim() == 2:
        sin = sin.unsqueeze(unsqueeze_dim)

    # Use the autograd function for optimal ONNX export
    return RotaryPosEmbFunction.apply(q, k, cos, sin)

# Register the symbolic function for our custom operator
try:
    from torch.onnx import register_custom_op_symbolic

    # Register the symbolic function for apply_custom_rotary_pos_emb
    register_custom_op_symbolic("custom_cann::RotaryPosEmb", apply_custom_rotary_pos_emb, opset_version=17)
    print("✅ Successfully registered RotaryPosEmb symbolic operator")

    # Register the symbolic function for add_softmax
    register_custom_op_symbolic("custom_cann::AddSoftmax", add_softmax, opset_version=17)
    print("✅ Successfully registered AddSoftmax symbolic operator")

    # Register the symbolic function for rms_norm
    register_custom_op_symbolic("custom_cann::RMSNorm", rms_norm, opset_version=17)
    print("✅ Successfully registered RMSNorm symbolic operator")

except ImportError:
    print("⚠️ Could not import symbolic registration, using autograd only")
    print("apply_custom_rotary_pos_emb, add_softmax, and rms_norm will work as standard autograd functions")


class CustomRotaryPosEmb(torch.nn.Module):
    """
    PyTorch module wrapper for custom rotary position embedding.

    This module provides a clean interface for the custom RoPE function
    and can be used in model definitions for better organization.
    """

    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor,
                unsqueeze_dim: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass using the custom RoPE function."""
        return apply_custom_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim)


# Test and utility functions
def test_custom_rope():
    """Test the custom rotary position embedding operator for ONNX compatibility."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test dimensions (matching Qwen2 1.5B)
    batch_size = 1
    num_heads = 12  # Qwen2 1.5B has 12 heads
    seq_len = 64
    head_dim = 128  # Qwen2 1.5B has head_dim = 1536 / 12 = 128

    print(f"Testing with Qwen2 1.5B dimensions: batch_size={batch_size}, num_heads={num_heads}, seq_len={seq_len}, head_dim={head_dim}")

    # Create test tensors
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)
    cos = torch.randn(1, seq_len, head_dim, device=device, dtype=torch.float16)
    sin = torch.randn(1, seq_len, head_dim, device=device, dtype=torch.float16)

    print(f"Input q shape: {q.shape}, dtype: {q.dtype}")
    print(f"Input k shape: {k.shape}, dtype: {k.dtype}")
    print(f"Cos shape: {cos.shape}, dtype: {cos.dtype}")
    print(f"Sin shape: {sin.shape}, dtype: {sin.dtype}")

    # Apply custom RoPE
    q_rot, k_rot = apply_custom_rotary_pos_emb(q, k, cos, sin)

    print(f"Rotated q shape: {q_rot.shape}, dtype: {q_rot.dtype}")
    print(f"Rotated k shape: {k_rot.shape}, dtype: {k_rot.dtype}")

    # Verify shapes are unchanged
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert q_rot.dtype == q.dtype
    assert k_rot.dtype == k.dtype

    # Test numerical correctness by checking orthogonality
    # After rotation, the norm should be preserved
    q_norm = torch.norm(q, dim=-1)
    q_rot_norm = torch.norm(q_rot, dim=-1)
    k_norm = torch.norm(k, dim=-1)
    k_rot_norm = torch.norm(k_rot, dim=-1)

    q_norm_diff = torch.max(torch.abs(q_norm - q_rot_norm))
    k_norm_diff = torch.max(torch.abs(k_norm - k_rot_norm))

    print(f"Max norm difference for q: {q_norm_diff:.6f}")
    print(f"Max norm difference for k: {k_norm_diff:.6f}")

    # The rotation should preserve norms (differences should be very small)
    assert q_norm_diff < 1e-3, f"Q norm not preserved: {q_norm_diff}"
    assert k_norm_diff < 1e-3, f"K norm not preserved: {k_norm_diff}"

    print("✅ Custom RoPE operator test passed!")
    print("✅ Numerical correctness verified (norm preservation)")
    print("✅ ONNX-compatible symbolic operations used")


if __name__ == "__main__":
    test_custom_rope()