"""
Heatmap: which part of the photo made the model choose its answer.

    GradCam          Grad-CAM for a trained Keras CNN (needs TensorFlow)
    HeatmapRenderer  draws the heatmap over the photo and saves it as a JPEG (numpy + Pillow only)

How Grad-CAM works:
  1. Run the photo through the model and keep the last convolution feature map
     (for example 7x7x1280 in EfficientNetB0).
  2. Ask TensorFlow how much the score of the chosen disease changes when each
     feature channel changes (the gradients).
  3. The average gradient of a channel is its importance. Adding up the channels,
     each times its importance, gives a small 7x7 map. Only positive values are kept.
  4. The small map is stretched to the photo size: red = looked here most.

Paper: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", 2017.
"""
import io

import numpy as np
from PIL import Image


def normalise(cam: np.ndarray) -> np.ndarray:
    """Scale to 0..1 (all zeros stays all zeros)."""
    cam = np.maximum(np.asarray(cam, dtype=np.float32), 0)
    top = float(cam.max())
    return cam / top if top > 0 else cam


class GradCam:
    """
    Grad-CAM for the LeafCare models. They are a chain of layers:

        own CNNs:      image -> rescale -> conv blocks ... "last_conv" ... -> dense -> score
        EfficientNet:  image -> efficientnetb0 (7x7x1280) -> pooling -> dropout -> probabilities

    The feature map used is the layer named "last_conv" if there is one,
    otherwise the last layer whose output is still an image-like (4D) map.
    """

    PREFERRED_LAYER = "last_conv"

    def __init__(self, model, tf):
        self.tf = tf
        self.layers = [layer for layer in model.layers if type(layer).__name__ != "InputLayer"]

    def __call__(self, batch: np.ndarray, class_index: int) -> np.ndarray:
        """Heatmap (height, width) with values 0..1 for the first photo in the batch."""
        tf = self.tf
        x = tf.convert_to_tensor(batch[:1], dtype=tf.float32)

        with tf.GradientTape() as tape:
            feature_maps = []
            for layer in self.layers:
                x = layer(x, training=False)
                if len(x.shape) == 4:
                    tape.watch(x)          # also works when the layers are frozen
                    feature_maps.append((layer.name, x))
            if not feature_maps:
                raise ValueError("The model has no convolution feature map for Grad-CAM.")
            features = dict(feature_maps).get(self.PREFERRED_LAYER, feature_maps[-1][1])
            score = self.class_score(x, class_index)

        grads = tape.gradient(score, features)                          # (1, h, w, channels)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)     # importance of each channel
        cam = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))    # (1, h, w)
        return normalise(cam.numpy()[0])

    @staticmethod
    def class_score(outputs, class_index: int):
        """Score of the chosen class. A single sigmoid output is p(second class)."""
        if outputs.shape[-1] == 1:
            p = outputs[:, 0]
            return p if class_index == 1 else 1 - p
        return outputs[:, class_index]


class HeatmapRenderer:
    """Draws a 0..1 heatmap over the photo: blue = not used, red = looked here most."""

    def __init__(self, max_side: int = 800, quality: int = 85):
        self.max_side = max_side
        self.quality = quality

    @staticmethod
    def colorize(values: np.ndarray) -> np.ndarray:
        """0..1 -> RGB colours from blue through green and yellow to red ("jet" colour map)."""
        v = np.clip(values, 0, 1)[..., np.newaxis]
        centres = np.array([3, 2, 1], dtype=np.float32)        # red, green, blue
        rgb = np.clip(1.5 - np.abs(4 * v - centres), 0, 1)
        return (rgb * 255).astype(np.float32)

    def overlay(self, photo: Image.Image, cam: np.ndarray) -> Image.Image:
        img = photo.convert("RGB")
        img.thumbnail((self.max_side, self.max_side))
        small = Image.fromarray((normalise(cam) * 255).astype(np.uint8))
        values = np.asarray(small.resize(img.size, Image.BILINEAR), dtype=np.float32) / 255

        alpha = (0.15 + 0.5 * values)[..., np.newaxis]     # strong colour only where it matters
        mixed = np.asarray(img, dtype=np.float32) * (1 - alpha) + self.colorize(values) * alpha
        return Image.fromarray(mixed.clip(0, 255).astype(np.uint8))

    def to_jpeg(self, photo: Image.Image, cam: np.ndarray) -> bytes:
        buf = io.BytesIO()
        self.overlay(photo, cam).save(buf, "JPEG", quality=self.quality)
        return buf.getvalue()
