import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


RESULTS_CSV = "results.csv"
IMAGE_DIR = "images/r100"
NUM_SAMPLES = 5


def show_images(df, title):
    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    fig.suptitle(title, fontsize=14)

    if len(df) == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, df.iterrows()):
        img_path = os.path.join(IMAGE_DIR, row["image"])

        try:
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
            ax.axis("off")

            ax.set_title(
                f"Score: {row['final_score']:.2f}\n{row['explanation']}",
                fontsize=8
            )
        except Exception as e:
            ax.text(0.5, 0.5, "Image load failed", ha="center")
            ax.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    df = pd.read_csv(RESULTS_CSV)

    df_sorted = df.sort_values("final_score", ascending=False)

    top_images = df_sorted.head(NUM_SAMPLES)
    bottom_images = df_sorted.tail(NUM_SAMPLES)

    show_images(top_images, "Top 5 Selected Images")
    show_images(bottom_images, "Bottom 5 Rejected Images")


if __name__ == "__main__":
    main()