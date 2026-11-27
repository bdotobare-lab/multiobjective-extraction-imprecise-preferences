"""Figure 1: diagram of the decision framework (three stages and the five user inputs).
Called by run_analysis.py; writes Figure_1_framework.pdf, .png (600 dpi) and .tif (1000 dpi,
RGB, LZW). Uses no data.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermilion": "#D55E00",
      "black": "#000000", "grey": "#555555"}
BW, BH = 40.0, 17.0                                 # box size (mm)
XS4 = [12.0, 56.67, 101.33, 146.0]
XS3 = [12.0, 79.0, 146.0]
Y1, Y2, Y3 = 86.0, 55.0, 24.0
FILL = {"gen": "#E8F1F8", "pref": "#FBF1DF", "dec": "#E3F3EE"}
EDGE = {"gen": OI["blue"], "pref": OI["orange"], "dec": OI["green"]}


def draw(out_dir):
    """Draw with matplotlib's default style (independent of the other figures)."""
    with plt.rc_context():
        plt.rcdefaults()
        _draw(Path(out_dir))


def _draw(out_dir):
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "font.family": "Arial", "font.size": 7.0})
    mm = 1 / 25.4
    fig = plt.figure(figsize=(190 * mm, 112 * mm))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 190)
    ax.set_ylim(0, 112)
    ax.set_axis_off()

    def box(x, y, text, stage, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0,rounding_size=2.0",
                                    linewidth=1.1, edgecolor=EDGE[stage], facecolor=FILL[stage]))
        ax.text(x + BW / 2, y + BH / 2, text, ha="center", va="center", fontsize=7.2,
                fontweight="bold" if bold else "normal", linespacing=1.22, color=OI["black"])

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     linewidth=0.9, color=OI["black"], shrinkA=0, shrinkB=0))

    def user_input(x, y, n):
        ax.add_patch(Circle((x, y), 2.7, facecolor=OI["vermilion"], edgecolor="white", linewidth=0.8, zorder=5))
        ax.text(x, y, str(n), ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=6)

    def stage_label(y, stage, text):
        ax.add_patch(FancyBboxPatch((4.0, y), 2.2, BH, boxstyle="round,pad=0,rounding_size=0.8",
                                    linewidth=0, facecolor=EDGE[stage]))
        ax.text(2.6, y + BH / 2, text, ha="center", va="center", rotation=90, fontsize=6.8,
                color=OI["grey"], style="italic")

    stage_label(Y1, "gen", "Stage 1 · no preferences")
    box(XS4[0], Y1, "Designed experiment\n(one response\nper objective)", "gen")
    box(XS4[1], Y1, "Response surface\nmodels fitted and\nvalidated per objective", "gen")
    box(XS4[2], Y1, "Pareto front over an\nexplicit operating domain\n(NSGA-II + local refinement)", "gen")
    box(XS4[3], Y1, "External verification\n(independent grids,\ndominance test)", "gen")
    for i in range(3):
        arrow(XS4[i] + BW, Y1 + BH / 2, XS4[i + 1], Y1 + BH / 2)

    stage_label(Y2, "pref", "Stage 2 · declared weights")
    box(XS4[0], Y2, "Desirability selection\non the verified front\n(weighted geometric mean)", "pref")
    box(XS4[1], Y2, "Grid of preference\nweights over the\npreference simplex", "pref")
    box(XS4[2], Y2, "Ternary preference–\noperation map\n(condition per weighting)", "pref", bold=True)
    box(XS4[3], Y2, "Acceptability under\nimprecise weights\n(randomly sampled weights,\noperational cells)", "pref")
    for i in range(2):
        arrow(XS4[i] + BW, Y2 + BH / 2, XS4[i + 1], Y2 + BH / 2)
    xb, yb = XS4[0] + BW - 6.0, Y2 - 5.0              # branch: same selection, sampled weights
    ax.plot([xb, xb], [Y2, yb], color=OI["black"], linewidth=0.9)
    ax.plot([xb, XS4[3] + BW / 2], [yb, yb], color=OI["black"], linewidth=0.9)
    arrow(XS4[3] + BW / 2, yb, XS4[3] + BW / 2, Y2)
    ax.text((xb + XS4[3] + BW / 2) / 2, yb - 1.2, "same selection, randomly sampled weights",
            ha="center", va="top", fontsize=6.8, color=OI["grey"])
    yv = Y2 + BH + 7.0                                  # verified front feeds the selection
    ax.plot([XS4[3] + BW / 2, XS4[3] + BW / 2], [Y1, yv], color=OI["black"], linewidth=0.9)
    ax.plot([XS4[3] + BW / 2, XS4[0] + BW / 2], [yv, yv], color=OI["black"], linewidth=0.9)
    arrow(XS4[0] + BW / 2, yv, XS4[0] + BW / 2, Y2 + BH)
    ax.text((XS4[0] + XS4[3] + BW) / 2, yv + 1.2, "verified front", ha="center", va="bottom",
            fontsize=6.8, color=OI["grey"])

    stage_label(Y3, "dec", "Stage 3 · decision")
    box(XS3[0], Y3, "Experimental relevance\n(front differences vs.\nprediction uncertainty)", "dec")
    box(XS3[1], Y3, "Model-based robust\noperating region\n(joint prediction bounds,\ntolerated loss)", "dec")
    box(XS3[2], Y3, "Recommended condition\nand experimental\nvalidation", "dec")
    arrow(XS3[0] + BW, Y3 + BH / 2, XS3[1], Y3 + BH / 2)
    arrow(XS3[1] + BW, Y3 + BH / 2, XS3[2], Y3 + BH / 2)
    arrow(XS4[0] + BW / 2, Y2, XS3[0] + BW / 2, Y3 + BH)
    ax.text(XS4[0] + BW / 2 - 1.5, (Y2 + Y3 + BH) / 2 - 2.0, "recommended\ncondition", ha="right",
            va="center", fontsize=6.8, color=OI["grey"])

    for x, y, n in ((XS4[0], Y1, 1), (XS4[1], Y1, 1), (XS4[2], Y1, 2), (XS4[0], Y2, 3),
                    (XS4[3], Y2, 4), (XS3[1], Y3, 5)):
        user_input(x + 1.0, y + BH - 1.0, n)
    legend = ("User inputs:  (1) experimental design and validated response models for each objective;  "
              "(2) operating domain, including equipment constraints;\n"
              "(3) desirability limits (design targets) for each response;  "
              "(4) cell widths used to group operating conditions (operational cells);\n"
              "(5) tolerated loss of desirability (defines the operating region)")
    ax.text(12.0, 4.0, legend, ha="left", va="bottom", fontsize=6.8, color=OI["black"], linespacing=1.55)

    base = out_dir / "Figure_1_framework"
    fig.savefig(f"{base}.pdf", format="pdf")
    fig.savefig(f"{base}.png", format="png", dpi=600)
    fig.savefig(f"{base}.tif", format="tiff", dpi=1000, pil_kwargs={"compression": "tiff_lzw"})
    with Image.open(f"{base}.tif") as im:              # flatten RGBA to RGB on white
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.getchannel("A") if im.mode == "RGBA" else None)
    rgb.save(f"{base}.tif", format="TIFF", dpi=(1000, 1000), compression="tiff_lzw")
    plt.close(fig)
