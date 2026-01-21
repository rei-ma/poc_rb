# CLIP Agent PoC – Automated Image Pre-Selection

This project is a lightweight proof-of-concept exploring how
zero-shot vision–language models (CLIP) can assist editorial teams
by pre-selecting strong candidate images based on semantic criteria.

## Goals
- Reduce manual image review effort
- Preserve editorial control and transparency
- Validate feasibility with minimal cost and infrastructure

## Criteria Modeled
- On-Brand Aesthetic
- Peak Action
- Emotional Impact
- Technical Quality
- Composition

## Approach
- Zero-shot CLIP embeddings for semantic scoring
- openCV technical analysis for quality and composition
- Simple agent-inspired structure for prompts and weights
- Local execution (no cloud dependencies)