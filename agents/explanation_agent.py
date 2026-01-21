from typing import Dict


class ExplanationAgent:
    """
    Generates short, human-readable explanations
    for why an image scored the way it did.
    """

    def generate(self, scores: Dict[str, float]) -> str:
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        top = [k.replace("_", " ") for k, _ in sorted_scores[:2]]
        bottom, bottom_score = sorted_scores[-1]

        explanation = f"Strong {top[0]} and {top[1]}."

        if bottom_score < 0.4:
            explanation += f" Lower {bottom.replace('_', ' ')} due to technical or contextual factors."

        return explanation