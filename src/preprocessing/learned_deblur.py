
from pathlib import Path
from functools import partial
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = ROOT / "third_party/deblurganv2"
WEIGHTS = ROOT / "models/deblurganv2/fpn_mobilenet.h5"

sys.path.insert(0, str(VENDOR_DIR))

from models.fpn_mobilenet import FPNMobileNet


class DeblurGANv2:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        if not WEIGHTS.exists():
            raise FileNotFoundError(
                f"DeblurGAN-v2 weights not found: {WEIGHTS}"
            )

        # Instance Normalization (official architecture)
        norm_layer = partial(
            nn.InstanceNorm2d,
            affine=False,
            track_running_stats=True,
        )

        # Initialize MobileNet-based generator
        # pretrained=False avoids needing separate
        # ImageNet backbone weights.
        self.model = FPNMobileNet(
            norm_layer=norm_layer,
            pretrained=False,
        )

        # Load pretrained DeblurGAN-v2 checkpoint
        checkpoint = torch.load(
            WEIGHTS,
            map_location="cpu",
            weights_only=True,
        )

        state = checkpoint.get("model", checkpoint)

        # Remove DataParallel prefix if present
        state = {
            k.removeprefix("module."): v
            for k, v in state.items()
        }

        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)

        # Official inference uses train mode
        # for normalization statistics.
        self.model.train(True)

        print(f"DeblurGAN-v2 loaded on {self.device}")

    @torch.inference_mode()
    def deblur(self, image):
        """
        Input: uint8 BGR image
        Output: uint8 BGR image of same dimensions
        """
        if image is None or image.ndim != 3:
            raise ValueError("Expected a BGR image")

        h, w = image.shape[:2]

        # Upscale small license-plate crops
        scale = max(1.0, 128.0 / min(h, w))

        new_h = int(np.ceil(h * scale))
        new_w = int(np.ceil(w * scale))

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_CUBIC,
        )

        # BGR -> RGB
        rgb = cv2.cvtColor(
            resized, cv2.COLOR_BGR2RGB
        )

        # Normalize to [-1, 1]
        x = rgb.astype(np.float32) / 127.5 - 1.0

        # Pad dimensions to multiples of 32
        pad_h = (-new_h) % 32
        pad_w = (-new_w) % 32

        x = np.pad(
            x,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="reflect",
        )

        # HWC -> NCHW
        tensor = torch.from_numpy(
            np.ascontiguousarray(
                x.transpose(2, 0, 1)
            )
        ).unsqueeze(0).to(self.device)

        # Model inference
        prediction = self.model(tensor)

        # NCHW -> HWC
        output = (
            prediction.squeeze(0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        # Remove padding
        output = output[:new_h, :new_w]

        # Convert [-1, 1] to [0, 255]
        output = np.clip(
            (output + 1.0) * 127.5,
            0,
            255,
        ).astype(np.uint8)

        # RGB -> BGR
        output = cv2.cvtColor(
            output, cv2.COLOR_RGB2BGR
        )

        # Restore original dimensions
        output = cv2.resize(
            output,
            (w, h),
            interpolation=cv2.INTER_AREA,
        )

        return output
