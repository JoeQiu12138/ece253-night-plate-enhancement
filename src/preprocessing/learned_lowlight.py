
from pathlib import Path
import importlib.util

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = ROOT / "third_party/zero_dce/Zero-DCE_code"


class ZeroDCE:
    def __init__(self, device="cpu"):
        model_path = VENDOR_DIR / "model.py"
        weights_path = VENDOR_DIR / "snapshots/Epoch99.pth"

        if not model_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                "Zero-DCE source or checkpoint is missing"
            )

        # Unique module name avoids collision with LPRNet's model.
        spec = importlib.util.spec_from_file_location(
            "zero_dce_vendor_model", model_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.device = torch.device(device)
        self.model = module.enhance_net_nopool()

        state = torch.load(
            weights_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def enhance(self, image):
        """Input/output: uint8 BGR image."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = rgb.astype(np.float32) / 255.0

        tensor = torch.from_numpy(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))
        ).unsqueeze(0).to(self.device)

        _, enhanced, _ = self.model(tensor)

        output = enhanced.squeeze(0).permute(1, 2, 0)
        output = output.cpu().numpy()
        output = np.clip(
            np.rint(output * 255.0), 0, 255
        ).astype(np.uint8)

        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
