"""
Image encoder for causal modeling.

Converts images into dense embeddings for causal analysis.

Backends:
  1. PyTorch pretrained CNNs (ResNet, EfficientNet) — best quality
  2. Histogram of pixel statistics — lightweight fallback

Images can represent:
  - Visual treatments (e.g., advertising images)
  - Observational context (e.g., satellite imagery of location)
  - Medical imaging data
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from causality.multimodal.base import BaseEncoder


class ImageEncoder(BaseEncoder):
    """
    Image encoder using pretrained CNNs or statistical features.

    Parameters
    ----------
    backbone : str
        CNN backbone: 'resnet18', 'resnet50', 'efficientnet_b0', or 'histogram'.
    embedding_dim : int, optional
        If set, applies PCA to reduce to this dimension.
    device : str
        'cpu' or 'cuda'.
    image_size : tuple
        Target image size (height, width) for resizing.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        embedding_dim: Optional[int] = None,
        device: str = "cpu",
        image_size: tuple = (224, 224),
    ):
        self.backbone = backbone
        self._embedding_dim = embedding_dim
        self.device = device
        self.image_size = image_size

        self._model = None
        self._pca = None
        self._preprocess = None
        self._fitted = False
        self._actual_dim: Optional[int] = None

    def _load_model(self) -> None:
        """Load the CNN backbone."""
        if self.backbone == "histogram":
            self._actual_dim = 256 * 3  # R, G, B histograms
            return

        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms

            model_map = {
                "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, 512),
                "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT, 2048),
                "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT, 1280),
            }

            if self.backbone not in model_map:
                raise ValueError(f"Unknown backbone: {self.backbone}")

            model_fn, weights, feature_dim = model_map[self.backbone]
            model = model_fn(weights=weights)

            # Remove final classification layer
            if self.backbone.startswith("resnet"):
                model.fc = torch.nn.Identity()
            elif self.backbone.startswith("efficientnet"):
                model.classifier = torch.nn.Identity()

            model = model.to(self.device)
            model.eval()
            self._model = model
            self._actual_dim = feature_dim

            # Preprocessing pipeline
            self._preprocess = transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        except ImportError:
            import warnings
            warnings.warn(
                "PyTorch/torchvision not available. Falling back to histogram encoder.",
                UserWarning,
            )
            self.backbone = "histogram"
            self._actual_dim = 256 * 3

    def fit(self, images: List) -> "ImageEncoder":
        """
        Fit the encoder (loads model, optionally fits PCA).

        Parameters
        ----------
        images : list
            List of PIL Images, file paths, or numpy arrays.
        """
        self._load_model()

        if self._embedding_dim is not None and self._embedding_dim < self._actual_dim:
            from sklearn.decomposition import PCA
            embeddings = self._encode_batch(images)
            self._pca = PCA(n_components=min(self._embedding_dim, len(images) - 1))
            self._pca.fit(embeddings)
            self._actual_dim = self._embedding_dim

        self._fitted = True
        return self

    def transform(self, images: List) -> np.ndarray:
        """Encode images to embeddings."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        embeddings = self._encode_batch(images)
        if self._pca is not None:
            embeddings = self._pca.transform(embeddings)
        return embeddings

    def _encode_batch(self, images: List) -> np.ndarray:
        """Encode a batch of images."""
        results = []
        for img in images:
            results.append(self._encode_single(img))
        return np.vstack(results)

    def _encode_single(self, img) -> np.ndarray:
        """Encode a single image."""
        pil_img = self._load_image(img)

        if self.backbone == "histogram":
            return self._histogram_features(pil_img)

        import torch
        tensor = self._preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self._model(tensor)
        return embedding.cpu().numpy().flatten()[None, :]

    def _load_image(self, img):
        """Load image from various sources to PIL Image."""
        from PIL import Image
        if isinstance(img, (str, Path)):
            return Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            return Image.fromarray(img.astype(np.uint8)).convert("RGB")
        else:
            return img.convert("RGB")

    def _histogram_features(self, img) -> np.ndarray:
        """Extract histogram features (fallback encoder)."""
        import numpy as np
        img_arr = np.array(img)
        features = []
        for channel in range(3):
            hist, _ = np.histogram(img_arr[:, :, channel], bins=256, range=(0, 256))
            features.append(hist / (hist.sum() + 1e-8))
        return np.concatenate(features)[None, :]

    @property
    def embedding_dim(self) -> int:
        if self._actual_dim is None:
            raise RuntimeError("Call fit() first.")
        return self._actual_dim
