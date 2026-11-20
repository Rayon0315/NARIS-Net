from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from models.backbones.smt import smt_tiny

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKBONE_NAMES = ("smt_t", "resnet34", "vgg16", "mobilenet_v2", "mobilevit_s")
OUT_CHANNELS = (64, 128, 256, 512)
OUT_STRIDES = (4, 8, 16, 32)

DEFAULT_PRETRAINED_PATHS = {
    "smt_t": PROJECT_ROOT / "pretrained" / "smt" / "smt_tiny.pth",
    "resnet34": PROJECT_ROOT / "pretrained" / "backbones" / "resnet34-b627a593.pth",
    "vgg16": PROJECT_ROOT / "pretrained" / "backbones" / "vgg16-397923af.pth",
    "mobilenet_v2": PROJECT_ROOT
    / "pretrained"
    / "backbones"
    / "mobilenet_v2-7ebf99e0.pth",
    "mobilevit_s": PROJECT_ROOT
    / "pretrained"
    / "backbones"
    / "mobilevit_s.safetensors",
}


def _resolve_weights(backbone_name: str, weights_path: str | Path | None) -> Path:
    if backbone_name not in DEFAULT_PRETRAINED_PATHS:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. "
            f"Choose from: {', '.join(BACKBONE_NAMES)}"
        )
    path = (
        Path(weights_path).expanduser()
        if weights_path is not None
        else DEFAULT_PRETRAINED_PATHS[backbone_name]
    )
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained weights for backbone '{backbone_name}' "
            f"were not found: {path}\n"
            f"Download the corresponding ImageNet weights and save them "
            f"at this path, or pass --backbone-weights."
        )
    return path


def _load_checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading MobileViT-S .safetensors weights requires "
                "`pip install safetensors`."
            ) from exc
        state: Any = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {path}")

    keys = list(state)
    if keys and all(key.startswith("module.") for key in keys):
        state = {key[len("module.") :]: value for key, value in state.items()}
    if state and all(key.startswith("model.") for key in state):
        state = {key[len("model.") :]: value for key, value in state.items()}
    return state


def _load_torchvision_weights(
    model: nn.Module,
    path: Path,
    *,
    ignored_missing_prefixes: tuple[str, ...] = (),
    ignored_unexpected_prefixes: tuple[str, ...] = (),
) -> None:
    state = _load_checkpoint_state(path)
    incompatible = model.load_state_dict(state, strict=False)
    missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(ignored_missing_prefixes)
    ]
    unexpected = [
        key
        for key in incompatible.unexpected_keys
        if not key.startswith(ignored_unexpected_prefixes)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"Pretrained weight mapping failed for {path}. "
            f"Missing keys: {missing[:20]}; unexpected keys: {unexpected[:20]}"
        )


class _ConvBNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResNet34Backbone(nn.Module):
    out_channels = OUT_CHANNELS
    out_strides = OUT_STRIDES

    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        from torchvision.models import resnet34

        model = resnet34(weights=None)
        _load_torchvision_weights(model, weights_path)
        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.stem(image)
        s1 = self.layer1(x)
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return s1, s2, s3, s4


class VGG16Backbone(nn.Module):
    out_channels = OUT_CHANNELS
    out_strides = OUT_STRIDES

    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        # Match torchvision VGG16 feature-layer indices without allocating its
        # large ImageNet classification head.
        layers = []
        in_channels = 3
        for width in (
            64,
            64,
            "M",
            128,
            128,
            "M",
            256,
            256,
            256,
            "M",
            512,
            512,
            512,
            "M",
            512,
            512,
            512,
            "M",
        ):
            if width == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.extend(
                    [
                        nn.Conv2d(in_channels, int(width), kernel_size=3, padding=1),
                        nn.ReLU(inplace=True),
                    ]
                )
                in_channels = int(width)
        self.features = nn.Sequential(*layers)

        state = _load_checkpoint_state(weights_path)
        feature_state = {
            key[len("features.") :]: value
            for key, value in state.items()
            if key.startswith("features.")
        }
        if not feature_state:
            raise RuntimeError(f"No VGG16 feature weights found in {weights_path}")
        self.features.load_state_dict(feature_state, strict=True)

        self.project1 = _ConvBNAct(128, 64)
        self.project2 = _ConvBNAct(256, 128)
        self.project3 = _ConvBNAct(512, 256)
        self.project4 = nn.Identity()

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.features[:10](image)  # stride 4, 128 channels
        s1 = self.project1(x)
        x = self.features[10:17](x)  # stride 8, 256 channels
        s2 = self.project2(x)
        x = self.features[17:24](x)  # stride 16, 512 channels
        s3 = self.project3(x)
        x = self.features[24:31](x)  # stride 32, 512 channels
        s4 = self.project4(x)
        return s1, s2, s3, s4


class MobileNetV2Backbone(nn.Module):
    out_channels = OUT_CHANNELS
    out_strides = OUT_STRIDES

    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        from torchvision.models import mobilenet_v2

        model = mobilenet_v2(weights=None)
        _load_torchvision_weights(model, weights_path)
        self.features = model.features
        del model

        self.project1 = _ConvBNAct(24, 64)
        self.project2 = _ConvBNAct(32, 128)
        self.project3 = _ConvBNAct(96, 256)
        self.project4 = _ConvBNAct(1280, 512)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = image
        for index in range(0, 4):
            x = self.features[index](x)
        s1 = self.project1(x)  # stride 4, 24 channels before projection

        for index in range(4, 7):
            x = self.features[index](x)
        s2 = self.project2(x)  # stride 8, 32 channels before projection

        for index in range(7, 14):
            x = self.features[index](x)
        s3 = self.project3(x)  # stride 16, 96 channels before projection

        for index in range(14, len(self.features)):
            x = self.features[index](x)
        s4 = self.project4(x)  # stride 32, 1280 channels before projection
        return s1, s2, s3, s4


class MobileViTSBackbone(nn.Module):
    out_channels = OUT_CHANNELS
    out_strides = OUT_STRIDES

    # timm/mobilevit_s.cvnets_in1k exposes five feature stages with
    # reductions (2, 4, 8, 16, 32) and channels (32, 64, 96, 128, 640).
    # NGS consumes the stride-(4, 8, 16, 32) pyramid.
    _INTERMEDIATE_INDICES = (1, 2, 3, 4)
    _INTERMEDIATE_CHANNELS = (64, 96, 128, 640)

    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "MobileViT-S requires timm. "
                "Install it with `pip install timm safetensors`."
            ) from exc

        # IMPORTANT:
        # Do not instantiate with features_only=True before loading the local
        # checkpoint. timm's feature wrapper rewrites module names such as
        # `stages.0` -> `stages_0`, while the official cvnets checkpoint keeps
        # the original classification-model names. Load the original model
        # first, then obtain multiscale maps through forward_intermediates().
        try:
            self.encoder = timm.create_model(
                "mobilevit_s.cvnets_in1k",
                pretrained=False,
            )
        except Exception:
            # Older timm releases may not expose the pretrained tag in the
            # model name, but the base architecture has the same parameter
            # layout used by this checkpoint.
            self.encoder = timm.create_model(
                "mobilevit_s",
                pretrained=False,
            )

        state = _load_checkpoint_state(weights_path)
        incompatible = self.encoder.load_state_dict(state, strict=False)

        # The local file is the ImageNet classifier checkpoint for the same
        # MobileViT-S architecture, so all backbone parameters should map
        # directly. Classifier-only differences are harmless for NGS.
        ignored_prefixes = ("head.", "classifier.", "conv_head.", "bn2.")
        missing = [
            key
            for key in incompatible.missing_keys
            if not key.startswith(ignored_prefixes)
        ]
        unexpected = [
            key
            for key in incompatible.unexpected_keys
            if not key.startswith(ignored_prefixes)
        ]
        if missing or unexpected:
            raise RuntimeError(
                f"MobileViT-S pretrained weight mapping failed for {weights_path}. "
                f"Missing keys: {missing[:20]}; unexpected keys: {unexpected[:20]}"
            )

        if not hasattr(self.encoder, "forward_intermediates"):
            raise RuntimeError(
                "The installed timm version does not expose "
                "MobileViT.forward_intermediates(). Upgrade timm with "
                "`pip install -U timm`."
            )

        self.projections = nn.ModuleList(
            _ConvBNAct(in_channels, out_channels)
            for in_channels, out_channels in zip(
                self._INTERMEDIATE_CHANNELS,
                OUT_CHANNELS,
            )
        )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.encoder.forward_intermediates(
            image,
            indices=list(self._INTERMEDIATE_INDICES),
            intermediates_only=True,
        )
        if len(features) != len(self.projections):
            raise RuntimeError(
                "Unexpected MobileViT-S intermediate feature count: "
                f"got {len(features)}, expected {len(self.projections)}."
            )
        return tuple(
            projection(feature)
            for feature, projection in zip(features, self.projections)
        )


def build_backbone(
    backbone_name: str = "smt_t",
    pretrained_path: str | Path | None = None,
) -> nn.Module:
    if backbone_name not in BACKBONE_NAMES:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. "
            f"Choose from: {', '.join(BACKBONE_NAMES)}"
        )

    weights_path = _resolve_weights(backbone_name, pretrained_path)
    if backbone_name == "smt_t":
        return smt_tiny(pretrained_path=weights_path)
    if backbone_name == "resnet34":
        return ResNet34Backbone(weights_path)
    if backbone_name == "vgg16":
        return VGG16Backbone(weights_path)
    if backbone_name == "mobilenet_v2":
        return MobileNetV2Backbone(weights_path)
    return MobileViTSBackbone(weights_path)
