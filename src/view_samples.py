"""Show the lines we flagged, plus the widest and some typical ones."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

IAM = Path(__file__).resolve().parents[1] / "dataset" / "iam"
df = pd.read_csv(IAM / "labels_clean.csv")

groups = {
    "Text '#'": df[df["transcription"] == "#"],
    "Text 'Sentence Database'": df[df["transcription"] == "Sentence Database"],
    "Widest lines": df.nlargest(3, "width"),
    "Typical lines": df.sample(3, random_state=42),
}
rows = [(t, r) for t, g in groups.items() for _, r in g.head(3).iterrows()]

fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.6 * len(rows)))
for ax, (title, r) in zip(axes, rows):
    ax.imshow(Image.open(IAM / r["image_path"]), cmap="gray")
    ax.axis("off")
    ax.set_title(f'{title} | {r["split"]} | {r["transcription"][:60]}',
                 fontsize=8, loc="left")
plt.tight_layout()
out = IAM.parent / "processed" / "samples.png"
plt.savefig(out, dpi=120)
print("Saved", out)