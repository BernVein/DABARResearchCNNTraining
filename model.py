import timm
import torch
from torch import nn


class RawMatCNN(nn.Module):
    def __init__(self, num_outputs: int, freeze_encoder: bool = True):
        super().__init__()

        if num_outputs < 1:
            raise ValueError("num_outputs must be positive")
        # https://huggingface.co/timm/tf_mobilenetv3_small_100.in1k
        # https://github.com/huggingface/pytorch-image-models?tab=Apache-2.0-1-ov-file
        # MobileNetV3-Small with Google's TensorFlow weights (Apache-2.0),
        # ported by timm. num_classes=0 returns pooled, flattened features.
        self.encoder = timm.create_model(
            "tf_mobilenetv3_small_100",
            pretrained=True,
            num_classes=0,
        )
        # Width after the 1x1 conv_head: 1024, not torchvision's 576.
        feature_size = self.encoder.head_hidden_size

        self.freeze_encoder = freeze_encoder
        self.encoder.requires_grad_(not freeze_encoder)
        if freeze_encoder:
            self.encoder.eval()

        self.head = nn.Sequential(
            nn.Linear(feature_size * 2, 128),
            nn.ReLU(),
            nn.Linear(128, num_outputs),
        )

    def train(self, mode=True):
        super().train(mode)
        
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def extract_features(self, whole, patches):
        batch_size, patch_count = patches.shape[:2]

        features = self.encoder(patches.flatten(0, 1))
        features = features.reshape(batch_size, patch_count, -1)

        return torch.cat([
            features.mean(dim=1),
            features.std(dim=1, unbiased=False),
        ], dim=1)

    def forward(self, whole, patches):
        return self.head(self.extract_features(whole, patches))


class FlipAverage(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, whole, patches):
        total = 0
        for flip in (False, True):
            view = patches.flip(-1) if flip else patches
            for _ in range(4):
                total = total + self.model(whole, view)
                view = view.transpose(-2, -1).flip(-1)  # quarter turn
        return total / 8
