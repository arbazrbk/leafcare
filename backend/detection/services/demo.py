import random

import numpy as np
from PIL import Image, ImageFilter

from .images import LeafImage


class DemoPredictor:
    """
    Fake answers for a step whose model is not trained yet,
    so the website can be tested end to end. Never used once all models exist.
    """

    def leaf_probability(self, image: LeafImage) -> float:
        """Share of green / yellow-green pixels in the photo."""
        px = image.small_array()
        r, g, b = px[..., 0], px[..., 1], px[..., 2]
        green = (g > r + 8) & (g > b + 8)
        yellow_green = (g > b + 25) & (r > b + 25) & (np.abs(r - g) < 35)
        share = float(np.mean(green | yellow_green))
        return float(np.clip(share * 2.2, 0.02, 0.98))

    @staticmethod
    def spot_masks(image: LeafImage, size=(112, 112)) -> tuple[np.ndarray, np.ndarray]:
        """(green leaf pixels, brown / yellow spot pixels) - a simple colour rule."""
        px = image.small_array(size)
        r, g, b = px[..., 0], px[..., 1], px[..., 2]
        green = (g > r + 8) & (g > b + 8)
        colourful = px.max(axis=-1) - px.min(axis=-1) > 40        # skip grey / white background
        spots = (r >= g - 10) & (r > b + 25) & colourful
        return green, spots

    def spot_map(self, image: LeafImage) -> np.ndarray:
        """
        Stand-in for Grad-CAM: brown and yellow spots on the leaf (0..1).
        This is only a colour rule, NOT what a trained model looked at.
        """
        _, spots = self.spot_masks(image)
        blurred = Image.fromarray((spots * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
        values = np.asarray(blurred, dtype=np.float32)
        return values / values.max() if values.max() > 0 else values

    def unhealthy_probability(self, image: LeafImage) -> float:
        """
        Stand-in for the health CNN: how much of the leaf is covered by brown / yellow spots.
        Only spots INSIDE the green leaf count (the green area is grown and shrunk again,
        which fills the spots but not the background), so brown soil, bark or a stem at
        the edge of the leaf do not make a healthy leaf look sick.
        Clean green leaf -> about 0.1 (healthy); about 3% spots -> 0.5; 6% or more -> sick.
        """
        green, spots = self.spot_masks(image)
        mask = Image.fromarray((green * 255).astype(np.uint8))
        inside_leaf = np.asarray(mask.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))) > 0
        spots_on_leaf = spots & inside_leaf
        leaf_area = int(green.sum() + spots_on_leaf.sum())
        share = spots_on_leaf.sum() / leaf_area if leaf_area else 0.0
        return float(np.clip(0.1 + share * 15, 0.03, 0.97))

    def rank_diseases(self, class_names: list, rng: random.Random) -> list[tuple[str, float]]:
        names = list(class_names)
        rng.shuffle(names)
        top = 0.55 + rng.random() * 0.42
        rest = 1 - top
        probs = [top]
        for _ in names[1:]:
            part = rest * (0.4 + rng.random() * 0.3)
            probs.append(part)
            rest -= part
        probs[-1] += rest
        return sorted(zip(names, probs), key=lambda p: p[1], reverse=True)
