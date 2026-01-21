
# agents/technical_quality_scorer.py

import cv2
import numpy as np
from PIL import Image


class TechnicalQualityScorer:
    """
    Scores basic technical image quality using simple,
    explainable computer vision heuristics.
    """

    def score(self, image_path: str) -> float:
        """
        Returns a normalized technical quality score between 0 and 1.
        """
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        blur_score = self._sharpness_score(image_np)
        exposure_score = self._exposure_score(image_np)

        # Equal weighting for simplicity
        final_score = 0.5 * blur_score + 0.5 * exposure_score
        return float(final_score)

    def _sharpness_score(self, image: np.ndarray) -> float:
        """
        Measures image sharpness using the variance of the Laplacian.
        Higher variance = sharper image.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Normalize to 0–1 range (empirical, not perfect)
        return min(variance / 1000.0, 1.0)

    def _exposure_score(self, image: np.ndarray) -> float:
        """
        Measures whether the image is under- or over-exposed
        using average brightness.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        mean_intensity = gray.mean()

        # Ideal brightness roughly around mid-range
        ideal = 127
        deviation = abs(mean_intensity - ideal)

        # Normalize so closer to ideal = higher score
        return max(0.0, 1.0 - (deviation / ideal))