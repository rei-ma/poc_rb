import cv2
import numpy as np
from PIL import Image


class CompositionScorer:
    """
    Scores image composition based on subject prominence
    and simple framing heuristics.
    """

    def score(self, image_path: str) -> float:
        """
        Returns a normalized composition score between 0 and 1.
        """
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        saliency_score = self._saliency_score(image_np)
        center_score = self._center_bias_score(image_np)

        # Slightly favor subject prominence over center bias
        final_score = 0.6 * saliency_score + 0.4 * center_score
        return float(final_score)

    def _saliency_score(self, image: np.ndarray) -> float:
        """
        Approximates subject prominence using image contrast.
        High variance suggests a dominant subject.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        contrast = gray.std()

        # Normalize contrast to 0–1 range
        return min(contrast / 80.0, 1.0)

    def _center_bias_score(self, image: np.ndarray) -> float:
        """
        Measures whether visual energy is concentrated near the center.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        center_region = gray[
            int(0.25 * h):int(0.75 * h),
            int(0.25 * w):int(0.75 * w)
        ]

        center_energy = center_region.std()
        total_energy = gray.std() + 1e-6

        ratio = center_energy / total_energy
        return min(ratio, 1.0)