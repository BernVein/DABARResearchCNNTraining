import timm
import torch
from torch import nn


class RawMatCNN(nn.Module):
    def __init__(self, num_outputs: int):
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

        self.encoder.requires_grad_(False)
        self.encoder.eval()

        self.head = nn.Sequential(
            nn.Linear(feature_size * 3, 128),
            nn.ReLU(),
            nn.Linear(128, num_outputs),
        )

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen BatchNorm statistics unchanged.
        self.encoder.eval()
        return self

    def extract_features(self, whole, patches):
        batch_size, patch_count = patches.shape[:2]

        views = torch.cat([whole.unsqueeze(1), patches], dim=1)
        features = self.encoder(views.flatten(0, 1))
        features = features.reshape(batch_size, patch_count + 1, -1)

        global_features = features[:, 0]
        local_features = features[:, 1:]

        combined = torch.cat([
            global_features,
            local_features.mean(dim=1),
            local_features.std(dim=1, unbiased=False),
        ], dim=1)

        return combined

    def forward(self, whole, patches):
        return self.head(self.extract_features(whole, patches))
