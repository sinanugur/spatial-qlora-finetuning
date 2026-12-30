"""Plot study H&E sections with the 13 capture spots in each selected region."""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# The study stores RGB arrays as width x height x channels in R column order.
EXPORT = """
args <- commandArgs(trailingOnly=TRUE)
s <- readRDS(args[1])[[args[2]]]
stopifnot(!is.null(s), attr(s$imgs, "dim")[3] == 3)
rgb <- s$imgs
dims <- attr(rgb, "dim")
attributes(rgb) <- NULL
stopifnot(all(is.finite(rgb)), min(rgb) >= 0, max(rgb) <= 1)
writeBin(as.raw(round(rgb * 255)), args[3])
write.csv(s$spots, args[4], row.names=FALSE)
cat(dims[1:2])
"""


def load_section(path, slide, spots):
    with tempfile.TemporaryDirectory() as folder:
        raw, coords = Path(folder) / "rgb.bin", Path(folder) / "coords.csv"
        output = subprocess.check_output(
            ["Rscript", "--vanilla", "-e", EXPORT, path, slide, raw, coords], text=True
        )
        width, height = map(int, output.split())
        with coords.open() as f:
            locations = {(s["x"], s["y"]): (float(s["pixel_x"]), float(s["pixel_y"]))
                         for s in csv.DictReader(f)}
        assert len(locations) == len(spots)
        for s in spots:
            xy = locations[s["x"], s["y"]]
            assert np.allclose(xy, [float(s["px"]), float(s["py"])], atol=1e-5, rtol=0)
        return np.fromfile(raw, dtype=np.uint8).reshape(3, height, width).transpose(1, 2, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, help="Robjects/images from the ST TNBC archive")
    folder = parser.parse_args().images
    with (ROOT / "data/regions.csv").open() as f:
        regions = list(csv.DictReader(f))
    with (ROOT / "data/spots.csv").open() as f:
        grid = list(csv.DictReader(f))

    panels = []
    for sample in ["TNBC8", "TNBC52", "TNBC89"]:
        pair = [r for r in regions if r["sample"] == sample]
        spots = [s for s in grid if s["sample"] == sample]
        slide = pair[0]["slide"]
        rgb = load_section(folder / f"{sample}.RDS", slide, spots)
        panels.append((sample, slide, rgb, spots, pair))

    ratios = [rgb.shape[1] / rgb.shape[0] for _, _, rgb, _, _ in panels]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.95), width_ratios=ratios, layout="constrained")
    for ax, (sample, slide, rgb, spots, pair) in zip(axes, panels, strict=True):
        ax.imshow(rgb)
        for j, r in enumerate(pair):
            selected = [s for s in spots if s["region"] == r["region"]]
            assert len(selected) == 13
            x, y = np.array([(float(s["px"]), float(s["py"])) for s in selected]).T
            ax.scatter(x, y, facecolors="none", edgecolors="white", s=18, linewidths=2)
            ax.scatter(x, y, facecolors="none", edgecolors=f"C{j}", s=18, linewidths=1)
            dx = 18 if x.mean() < rgb.shape[1] / 2 else -18
            ax.annotate(r["region"], (x.mean(), y.mean()), xytext=(dx, 0),
                        textcoords="offset points", va="center", ha="left" if dx > 0 else "right",
                        bbox=dict(facecolor="white", edgecolor=f"C{j}", pad=1.6))
        ax.set_title(f"{sample}  ·  {slide}", fontsize=12)
        ax.set_axis_off()
    fig.savefig(ROOT / "figures/sections.jpg", dpi=200, pil_kwargs={"quality": 92})


if __name__ == "__main__":
    main()
