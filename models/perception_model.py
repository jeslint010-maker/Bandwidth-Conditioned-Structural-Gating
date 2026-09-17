import torch
import torch.nn as nn
import torchvision.models as models

class ReceiverPerceptionModel(nn.Module):
    """
    Downstream Perception Model operating at receiver side to compute
    perception-aware task loss L_task and object detection mAP on reconstructed images.
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        weights = models.ResNet50_Weights.DEFAULT
        resnet = models.resnet50(weights=weights)
        # Remove final classification layer to use as feature extractor
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, num_classes)
        )
        
        # Perception model remains frozen during compression training
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features)
        return features, logits

    def compute_task_loss(self, x, x_hat):
        """
        L_task = || Psi(x) - Psi(x_hat) ||_2^2
        """
        with torch.no_grad():
            feat_orig, _ = self.forward(x)
        feat_rec, _ = self.forward(x_hat)
        task_loss = torch.mean((feat_orig - feat_rec) ** 2)
        return task_loss
