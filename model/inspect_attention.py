"""Print and verify a tiny causal multi-head attention example."""

from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.attention import MultiHeadAttention, create_causal_mask


def main() -> None:
    """Run attention on a synthetic CPU sequence and print one head's weights."""
    torch.manual_seed(6)
    module = MultiHeadAttention(
        embedding_dim=8,
        num_heads=2,
        attention_dropout=0.0,
        use_causal_mask=True,
    ).eval()
    inputs = torch.randn(1, 4, 8)
    with torch.no_grad():
        outputs, weights = module(inputs, return_weights=True)

    mask = create_causal_mask(inputs.shape[1])
    if torch.count_nonzero(weights.masked_select(~mask)).item() != 0:
        raise RuntimeError("future positions received non-zero attention probability")
    if not torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-6):
        raise RuntimeError("attention probabilities do not sum to one")
    if not torch.isfinite(outputs).all().item() or not torch.isfinite(weights).all().item():
        raise RuntimeError("attention produced a non-finite value")

    print(f"Input shape: {tuple(inputs.shape)}")
    print(f"Output shape: {tuple(outputs.shape)}")
    print(f"Attention weights shape: {tuple(weights.shape)}")
    print("Causal mask (1 = allowed):")
    print(mask.to(dtype=torch.int32))
    print("Attention weights for batch 0, head 0:")
    for row in weights[0, 0].tolist():
        print(" ".join(f"{weight:.3f}" for weight in row))
    print("Future-token probabilities are zero; rows sum to one; outputs are finite.")


if __name__ == "__main__":
    main()
