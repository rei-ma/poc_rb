from typing import Dict, List


class PromptAgent:
    """
    Generates text prompts for each editorial scoring criterion.
    These prompts are used by CLIP to score images semantically.
    """

    def get_prompts(self) -> Dict[str, List[str]]:
        return {
            "on_brand": [
                "high-energy X sports photography",
                "dynamic and bold extreme sports moment",
                "iconic X athlete in action",
                "cinematic action sports image with strong branding",
            ],
            "peak_action": [
                "athlete at the peak of performance",
                "decisive moment during a sports competition",
                "high-speed action with dramatic motion",
                "critical moment that defines the event",
            ],
            "emotional_impact": [
                "intense emotion during competition",
                "focus and determination on an athlete's face",
                "celebration or disappointment after a decisive moment",
                "raw emotion captured in sports",
            ],
        }
