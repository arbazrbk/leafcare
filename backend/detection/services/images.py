import hashlib
import io
from functools import cached_property

import numpy as np
from PIL import Image, ImageOps


class LeafImage:
    """An uploaded photo, converted to RGB and ready for the models."""

    def __init__(self, raw_bytes: bytes):
        self.raw = raw_bytes
        img = Image.open(io.BytesIO(raw_bytes))   # raises OSError if not an image
        img = ImageOps.exif_transpose(img)         # fix rotated phone photos
        self.pil = img.convert("RGB")

    @classmethod
    def from_upload(cls, uploaded_file) -> "LeafImage":
        uploaded_file.seek(0)
        return cls(uploaded_file.read())

    @classmethod
    def from_saved(cls, field_file) -> "LeafImage":
        """A photo saved with an earlier scan (Django FieldFile)."""
        with field_file.open("rb") as f:
            return cls(f.read())

    def to_batch(self, size) -> np.ndarray:
        """Shape (1, height, width, 3), float32, values 0-255."""
        arr = np.asarray(self.pil.resize(size), dtype=np.float32)
        return arr[np.newaxis, ...]

    def to_jpeg(self, max_side: int = 800, quality: int = 85) -> bytes:
        """Smaller JPEG copy that is saved with the scan."""
        img = self.pil.copy()
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
        return buf.getvalue()

    def small_array(self, size=(64, 64)) -> np.ndarray:
        return np.asarray(self.pil.resize(size), dtype=np.int16)

    @cached_property
    def fingerprint(self) -> int:
        """Same photo -> same number (used to make demo answers repeatable)."""
        return int(hashlib.md5(self.raw).hexdigest()[:8], 16)
