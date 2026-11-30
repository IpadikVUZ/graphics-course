"""Convert the original Poly Haven 16-bit placement mask to Vulkan R8_UNORM."""
from pathlib import Path
import numpy as np
from PIL import Image

assets = Path(__file__).resolve().parent / "assets"
source = Image.open(assets / "sparse_grass_mask_1k.png")
if source.size != (1024, 1024) or source.mode not in ("I;16", "I;16B", "I;16L", "I"):
    raise ValueError("Expected the original 1024 x 1024 16-bit grayscale mask")
values = np.asarray(source, dtype=np.uint32)
if values.max() > 65535:
    raise ValueError("Invalid 16-bit mask range")
mask = ((values * 255 + 32767) // 65535).astype(np.uint8)
(assets / "grass_mask_r8.bin").write_bytes(mask.tobytes())
Image.fromarray(mask).save(assets / "grass_mask.png")
