# main.py

import os
import pandas as pd
from tqdm import tqdm

import torch
import open_clip
from PIL import Image

from agents.prompt_agent import PromptAgent
from agents.technical_quality_scorer import TechnicalQualityScorer
from agents.composition_scorer import CompositionScorer
from agents.explanation_agent import ExplanationAgent

from scoring.clip_scorer import ClipScorer
from scoring.normalizer import min_max_normalize


# -----------------------
# Configuration
# -----------------------

IMAGE_DIR = "images/r100"
OUTPUT_CSV = "results.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------
# CLIP Setup
# -----------------------

def load_clip():
    """
    Loads the CLIP model and preprocessing pipeline.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name="ViT-B-32",
        pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.to(DEVICE)
    model.eval()
    return model, preprocess, tokenizer


def encode_text(prompts, model, tokenizer):
    """
    Encodes text prompts into normalized CLIP embeddings.
    """
    tokens = tokenizer(prompts).to(DEVICE)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features /= features.norm(dim=-1, keepdim=True)
    return features


# -----------------------
# Main Pipeline
# -----------------------

def main():
    # 1. Load CLIP
    model, preprocess, tokenizer = load_clip()
    clip_scorer = ClipScorer(model, preprocess, DEVICE)

    # 2. Initialize agents
    prompt_agent = PromptAgent()
    explanation_agent = ExplanationAgent()
    tech_scorer = TechnicalQualityScorer()
    comp_scorer = CompositionScorer()

    # 3. Prepare CLIP prompt embeddings
    prompts = prompt_agent.get_prompts()

    brand_features = encode_text(prompts["on_brand"], model, tokenizer)
    action_features = encode_text(prompts["peak_action"], model, tokenizer)
    emotion_features = encode_text(prompts["emotional_impact"], model, tokenizer)

    # 4. First pass — collect raw scores
    raw_results = []

    for img_name in tqdm(os.listdir(IMAGE_DIR), desc="Scoring images"):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(IMAGE_DIR, img_name)

        raw_results.append({
            "image": img_name,
            "technical_quality": tech_scorer.score(img_path),
            "composition": comp_scorer.score(img_path),
            "on_brand": clip_scorer.score(img_path, brand_features),
            "peak_action": clip_scorer.score(img_path, action_features),
            "emotional_impact": clip_scorer.score(img_path, emotion_features),
        })

    # 5. Normalize each criterion across the batch
    for key in [
        "technical_quality",
        "composition",
        "on_brand",
        "peak_action",
        "emotional_impact",
    ]:
        normalized = min_max_normalize([r[key] for r in raw_results])
        for i, r in enumerate(raw_results):
            r[f"{key}_norm"] = normalized[i]

    # 6. Aggregate final score + explanation
    results = []

    for r in raw_results:
        final_score = (
            0.2 * r["technical_quality_norm"] +
            0.2 * r["composition_norm"] +
            0.2 * r["on_brand_norm"] +
            0.2 * r["peak_action_norm"] +
            0.2 * r["emotional_impact_norm"]
        )

        explanation = explanation_agent.generate({
            "technical_quality": r["technical_quality_norm"],
            "composition": r["composition_norm"],
            "on_brand": r["on_brand_norm"],
            "peak_action": r["peak_action_norm"],
            "emotional_impact": r["emotional_impact_norm"],
        })

        results.append({
            "image": r["image"],
            "technical_quality": r["technical_quality"],
            "composition": r["composition"],
            "on_brand": r["on_brand"],
            "peak_action": r["peak_action"],
            "emotional_impact": r["emotional_impact"],
            "final_score": final_score,
            "explanation": explanation,
        })

    # 7. Save results
    df = pd.DataFrame(results).sort_values("final_score", ascending=False)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\nTop 10 ranked images:")
    print(df.head(10)[["image", "final_score", "explanation"]])


if __name__ == "__main__":
    main()
