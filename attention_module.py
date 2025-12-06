"""
Calorie estimation CNN with spatial attention.

Architecture:
    Image (3 x 224 x 224)
      - ResNet34 backbone -> feature map (512 x 7 x 7)
      - Spatial attention module -> attention map (1 x 7 x 7)
      - Element-wise multiplication -> weighted feature map (512 x 7 x 7)
      - Global average pooling -> feature vector (512)
      - MLP regressor -> scalar calories
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights


class SpatialAttentionModule(nn.Module):
    """
    Spatial attention module that produces an attention map in [0, 1].

    Input:
        x: feature map of shape [B, C, H, W] (default C=512, H=W=7)

    Output:
        attention_map: [B, 1, H, W] with values in [0, 1].
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial attention map for input feature map."""
        return self.attention(x)


class AttentionCalorieCNN(nn.Module):
    """
    Full CNN with spatial attention for calorie regression.

    Components:
        1. ResNet34 backbone for feature extraction
        2. Spatial attention module
        3. Element-wise feature weighting
        4. Global average pooling
        5. MLP regressor to predict calories
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()

        # Backbone: ResNet34 truncated before avgpool and fc
        if pretrained:
            resnet = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        else:
            resnet = resnet34(weights=None)

        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # [B, 512, 7, 7]

        # Spatial attention over the spatial map
        self.attention_module = SpatialAttentionModule(in_channels=512)

        # MLP regressor on pooled features
        self.regressor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = True,
    ):
        """
        Forward pass.

        Args:
            x: input batch of images, shape [B, 3, 224, 224]
            return_attention: if True, also return the attention map

        Returns:
            calories: shape [B]
            attention_map: shape [B, 1, 7, 7] (if return_attention=True)
        """
        # 1) Extract spatial features
        features = self.backbone(x)  # [B, 512, 7, 7]

        # 2) Compute attention map
        attention_map = self.attention_module(features)  # [B, 1, 7, 7]

        # 3) Apply attention
        weighted_features = features * attention_map  # broadcast on channels

        # 4) Global average pooling
        pooled = F.adaptive_avg_pool2d(weighted_features, 1)  # [B, 512, 1, 1]
        pooled = pooled.flatten(1)  # [B, 512]

        # 5) Regress calories
        calories = self.regressor(pooled).squeeze(1)  # [B]

        if return_attention:
            return calories, attention_map
        return calories


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("=" * 60)
    print("AttentionCalorieCNN sanity check")
    print("=" * 60)

    model = AttentionCalorieCNN(pretrained=True, dropout=0.3)

    total_params = count_parameters(model)
    print(f"Total trainable parameters: {total_params:,}")

    backbone_params = count_parameters(model.backbone)
    attention_params = count_parameters(model.attention_module)
    regressor_params = count_parameters(model.regressor)

    print(f"  - Backbone (ResNet34): {backbone_params:,}")
    print(f"  - Attention module:    {attention_params:,}")
    print(f"  - Regressor MLP:       {regressor_params:,}")


    batch_size = 4
    dummy_images = torch.randn(batch_size, 3, 224, 224)

    model.eval()
    with torch.no_grad():
        preds, attn_maps = model(dummy_images, return_attention=True)

    print(f"Predictions shape:    {preds.shape}")
    print(f"Attention maps shape: {attn_maps.shape}")
    print(f"Dummy predictions (kcal): {preds.numpy()}")

    print("Attention map stats:")
    print(f"  min: {attn_maps.min():.4f}")
    print(f"  max: {attn_maps.max():.4f}")
    print(f"  mean: {attn_maps.mean():.4f}")
