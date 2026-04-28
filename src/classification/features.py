"""Visual and textual feature extraction for document classification.

Extracts features from document images using a lightweight ViT-style
visual encoder and a text encoder for OCR output, then fuses them
into a unified document representation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DocumentFeatures:
    """Extracted features for a document."""

    visual_features: np.ndarray  # (embed_dim,)
    text_features: np.ndarray  # (embed_dim,)
    fused_features: np.ndarray  # (embed_dim * 2,)
    ocr_text: str = ""


class PatchEmbedding(nn.Module):
    """Split image into patches and project to embedding dimension.

    Args:
        image_size: Input image size (square).
        patch_size: Size of each patch.
        in_channels: Number of input channels.
        embed_dim: Embedding dimension.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project image patches to embeddings.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Patch embeddings of shape (B, num_patches, embed_dim).
        """
        x = self.proj(x)  # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class TransformerBlock(nn.Module):
    """Single transformer encoder block with multi-head self-attention."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections."""
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class VisualEncoder(nn.Module):
    """Lightweight ViT-style encoder for document images.

    Args:
        image_size: Input image size.
        patch_size: Patch size for embedding.
        embed_dim: Embedding dimension.
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize positional embeddings with sinusoidal pattern."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract visual features from document image.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            CLS token features of shape (B, embed_dim).
        """
        patches = self.patch_embed(x)
        batch_size = x.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, patches], dim=1)
        x = x + self.pos_embed[:, :x.shape[1], :]
        x = self.blocks(x)
        x = self.norm(x)
        return x[:, 0]  # CLS token


class TextEncoder(nn.Module):
    """Simple text encoder using character-level embeddings and pooling.

    Args:
        vocab_size: Size of character vocabulary.
        embed_dim: Embedding dimension.
        max_length: Maximum text length.
        num_layers: Number of transformer layers.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 256,
        max_length: int = 512,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_length, embed_dim))
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads=4) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.max_length = max_length
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode text into a fixed-size representation.

        Args:
            token_ids: Integer tensor of shape (B, seq_len).

        Returns:
            Text features of shape (B, embed_dim).
        """
        x = self.embed(token_ids)
        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]
        x = self.blocks(x)
        x = self.norm(x)
        return x.mean(dim=1)  # Mean pooling


class FeatureExtractor:
    """Extract and fuse visual and textual features from documents.

    Args:
        image_size: Input image size for the visual encoder.
        embed_dim: Embedding dimension for both encoders.
        device: Torch device.
    """

    def __init__(
        self,
        image_size: int = 224,
        embed_dim: int = 256,
        device: Optional[str] = None,
    ) -> None:
        self.image_size = image_size
        self.embed_dim = embed_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.visual_encoder = VisualEncoder(image_size=image_size, embed_dim=embed_dim).to(self.device)
        self.text_encoder = TextEncoder(embed_dim=embed_dim).to(self.device)
        self.visual_encoder.eval()
        self.text_encoder.eval()

    @torch.no_grad()
    def extract(
        self, image_tensor: torch.Tensor, ocr_text: str
    ) -> DocumentFeatures:
        """Extract fused features from a document image and its OCR text.

        Args:
            image_tensor: Preprocessed image tensor of shape (1, 3, H, W).
            ocr_text: OCR-extracted text from the document.

        Returns:
            DocumentFeatures with visual, text, and fused representations.
        """
        image_tensor = image_tensor.to(self.device)
        visual_feat = self.visual_encoder(image_tensor)
        token_ids = self._tokenize(ocr_text)
        token_tensor = token_ids.unsqueeze(0).to(self.device)
        text_feat = self.text_encoder(token_tensor)
        visual_np = visual_feat[0].cpu().numpy()
        text_np = text_feat[0].cpu().numpy()
        fused = np.concatenate([visual_np, text_np])

        return DocumentFeatures(
            visual_features=visual_np,
            text_features=text_np,
            fused_features=fused,
            ocr_text=ocr_text,
        )

    def _tokenize(self, text: str, max_length: int = 512) -> torch.Tensor:
        """Convert text to character-level token IDs.

        Args:
            text: Input text string.
            max_length: Maximum sequence length.

        Returns:
            Token ID tensor of shape (seq_len,).
        """
        token_ids = [min(ord(c), 255) for c in text[:max_length]]
        if len(token_ids) < max_length:
            token_ids.extend([0] * (max_length - len(token_ids)))
        return torch.tensor(token_ids, dtype=torch.long)

    @torch.no_grad()
    def extract_visual_only(self, image_tensor: torch.Tensor) -> np.ndarray:
        """Extract only visual features.

        Args:
            image_tensor: Preprocessed image tensor.

        Returns:
            Visual feature vector.
        """
        image_tensor = image_tensor.to(self.device)
        feat = self.visual_encoder(image_tensor)
        return feat[0].cpu().numpy()

    @torch.no_grad()
    def extract_text_only(self, ocr_text: str) -> np.ndarray:
        """Extract only text features.

        Args:
            ocr_text: OCR text from the document.

        Returns:
            Text feature vector.
        """
        token_ids = self._tokenize(ocr_text).unsqueeze(0).to(self.device)
        feat = self.text_encoder(token_ids)
        return feat[0].cpu().numpy()


if __name__ == "__main__":
    extractor = FeatureExtractor(image_size=224, embed_dim=256)
    dummy_image = torch.randn(1, 3, 224, 224)
    dummy_text = "Invoice Number: INV-2024-001\nDate: 01/15/2024\nTotal: $1,250.00"
    features = extractor.extract(dummy_image, dummy_text)
    print(f"Visual features shape: {features.visual_features.shape}")
    print(f"Text features shape: {features.text_features.shape}")
    print(f"Fused features shape: {features.fused_features.shape}")
