import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexLinear(nn.Module):
    """
    Спрощена complex-linear: вважаємо, що останній вимір — це [Real, Imag],
    тобто dim ділиться навпіл.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        assert hidden_dim % 2 == 0, "hidden_dim має бути парним (real/imag)."
        self.half = hidden_dim // 2

        # Окремі лінійні шари для real та imag
        self.real = nn.Linear(self.half, self.half)
        self.imag = nn.Linear(self.half, self.half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, H] де H = 2 * half
        """
        real, imag = torch.split(x, self.half, dim=-1)

        # (a + ib) * (W_r + i W_i) ≈ (aW_r - bW_i) + i(aW_i + bW_r)
        r = self.real(real) - self.imag(imag)
        i = self.real(imag) + self.imag(real)

        return torch.cat([r, i], dim=-1)


def split_leaky_relu(z: torch.Tensor, negative_slope: float = 0.1) -> torch.Tensor:
    """
    LeakyReLU по real та imag одночасно (просто по всьому тензору).
    """
    return F.leaky_relu(z, negative_slope=negative_slope)


class FractalByteNet(nn.Module):
    """
    Byte-level FractalNet:

    * vocab_size = 256 (усі можливі байти)
    * Embedding: 256 -> embed_dim (за замовчуванням 384)
    * Fractal core: ComplexLinear + SplitLeakyReLU, T кроків рекурентно
    * Clamp в кожному кроці: [-3, 3]
    * Head: Linear(embed_dim -> 256)
    """

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 512,
        num_steps: int = 10,
        alpha: float = 0.3,
    ):
        super().__init__()

        assert embed_dim % 2 == 0, "embed_dim має бути парним (real/imag)."

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_steps = num_steps
        self.alpha = alpha

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.core = ComplexLinear(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: [B, T] (байти 0..255)
        return: logits [B, T, vocab_size]
        """
        # Embedding
        z = self.embedding(input_ids)  # [B, T, D]

        # Fractal recurrence
        for _ in range(self.num_steps):
            z_new = self.core(z)
            z_new = split_leaky_relu(z_new)
            z = (1.0 - self.alpha) * z + self.alpha * z_new
            z = torch.clamp(z, -3.0, 3.0)

        # Head
        logits = self.head(z)  # [B, T, vocab]
        return logits