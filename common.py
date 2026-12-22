"""Shared code, so training and inference preprocess images identically."""
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms
from ultralytics import YOLO

CLASSES = ["standing", "walking"]


def square_pad(img):
    """Pad to a square so that leg spread is not distorted by resizing."""
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(114, 114, 114))


def get_transform(train=False):
    steps = [transforms.Lambda(square_pad), transforms.Resize((224, 224))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
            transforms.RandomGrayscale(p=0.2),
            # stops the model from treating motion blur as "walking"
            transforms.RandomApply([transforms.GaussianBlur(5)], p=0.3),
        ]
    steps += [transforms.ToTensor()]  # YOLO classifiers expect 0..1 input
    return transforms.Compose(steps)


class ActivityNet(nn.Module):
    """ImageNet-pretrained YOLOv8n-cls with a new two-class output layer."""

    def __init__(self):
        super().__init__()
        layers = YOLO("yolov8n-cls.pt").model.model.float()
        head = layers[-1]
        self.features = nn.Sequential(*layers[:-1], head.conv, head.pool, nn.Flatten())
        self.classifier = nn.Linear(head.linear.in_features, len(CLASSES))
        for p in self.features.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.classifier(self.features(x))


def crop_person(frame, box, margin=0.1):
    """Crop one person from a BGR OpenCV frame and return an RGB PIL image."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
    return Image.fromarray(frame[y1:y2, x1:x2, ::-1].copy())
