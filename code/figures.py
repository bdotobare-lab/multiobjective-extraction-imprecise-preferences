"""Figures 2-7 and Supplementary Figures S1-S3 (PDF, PNG at 600 dpi; main figures also TIFF)."""
import io
import itertools
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image
from scipy import stats

import settings as S
import core as C
from preferences import TERNARY_VERTICES, barycentric

DPI = 600
DPI_TIFF = 1000
WIDTH_1COL, WIDTH_15COL, WIDTH_2COL = 90 / 25.4, 140 / 25.4, 190 / 25.4
PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "yellow": "#F0E442",
           "skyblue": "#56B4E9", "vermilion": "#D55E00", "purple": "#CC79A7", "black": "#000000",
           "grey": "#7F7F7F"}
TECH_COLOUR = {"HWE": PALETTE["vermilion"], "USAE": PALETTE["blue"]}
warnings.filterwarnings("ignore", message="This figure includes Axes that are not compatible")


def configure_style():
    plt.rcParams.update({
        "figure.dpi": DPI, "savefig.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white", "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
        "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.linewidth": 0.7, "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "figure.autolayout": False,
    })


def save(fig, folder, name, tiff=False):
    """PDF (embedded fonts) and PNG at 600 dpi; TIFF (RGB, 1000 dpi, LZW) for main figures."""
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(folder / f"{name}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    if tiff:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=DPI_TIFF, bbox_inches="tight", facecolor="white")
        buffer.seek(0)
        with Image.open(buffer) as image:
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            rgba = image.convert("RGBA")
            rgb.paste(rgba, mask=rgba.split()[3])
            rgb.save(folder / f"{name}.tif", dpi=(DPI_TIFF, DPI_TIFF), compression="tiff_lzw")
    plt.close(fig)


def panel_label(ax, letter, text="", dx=-0.02, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            va="bottom", ha="left")
    if text:
        ax.annotate(text, xy=(dx, dy), xycoords="axes fraction", xytext=(10, 0),
                    textcoords="offset points", fontsize=7.5, va="bottom", ha="left")


def ternary_frame(ax, labels=None):
    labels = labels or {"YR": "Yield", "WAC": "WAC", "SOL": "Solubility"}
    V = np.vstack([TERNARY_VERTICES[k] for k in ("YR", "WAC", "SOL")])
    ax.add_patch(Polygon(V, closed=True, fill=False, edgecolor=PALETTE["black"], lw=0.8))
    for f in (0.2, 0.4, 0.6, 0.8):
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            a = np.zeros(3); a[i] = f; a[j] = 1 - f
            b = np.zeros(3); b[i] = f; b[k] = 1 - f
            seg = barycentric(np.vstack([a, b]))
            ax.plot(seg[:, 0], seg[:, 1], color=PALETTE["grey"], lw=0.25, alpha=0.55, zorder=0)
    ax.text(*(TERNARY_VERTICES["WAC"] + np.array([0.0, 0.035])), labels["WAC"],
            ha="center", va="bottom", fontsize=7)
    ax.text(*(TERNARY_VERTICES["YR"] + np.array([0.03, -0.03])), labels["YR"],
            ha="left", va="top", fontsize=7)
    ax.text(*(TERNARY_VERTICES["SOL"] + np.array([-0.03, -0.03])), labels["SOL"],
            ha="right", va="top", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-0.16, 1.16); ax.set_ylim(-0.12, 0.99)
    ax.axis("off")


def dominant_factors(models, tech, n=2):
    """The two factors with the largest linear effects, scaled by each response's range."""
    if S.n_factors(tech) == n:
        return list(S.factors(tech))
    score = {x: 0.0 for x in S.factors(tech)}
    grid = C.regular_grid(tech, 21)
    for r in S.RESPONSES:
        model = models[(tech, r)]
        span = float(np.ptp(C.predict(model, grid))) or 1.0
        for x in S.factors(tech):
            if x in model["terms"]:
                score[x] += abs(float(model["beta"][model["terms"].index(x) + 1])) / span
    return [x for x, _ in sorted(score.items(), key=lambda z: -z[1])[:n]]


def thin_projection(points, threshold=0.98):
    """True when a 2-D projection is essentially a curve (PC1 share >= threshold)."""
    if len(points) < 4:
        return False
    span = np.ptp(points, axis=0)
    span[span == 0] = 1.0
    Z = (points - points.mean(axis=0)) / span
    _, sv, _ = np.linalg.svd(Z, full_matrices=False)
    return bool((sv ** 2)[0] / (sv ** 2).sum() >= threshold)


def p_text(p):
    if p < 0.001:
        return "p < 0.001"
    if p > 0.99:
        return "p > 0.99"
    return f"p = {p:.3f}"


# ------------------------------------------------------------------------------------------------
# Operating-region grid cells
# ------------------------------------------------------------------------------------------------
def region_cells_in_plane(region, tech, a, b, x_ref):
    """Cells of the region grid in the (a, b) plane; for three factors, the grid plane nearest
    to x_ref in the third factor."""
    X, inside = region["X"], region["inside"]
    plane_real = plane_ref_real = None
    if S.n_factors(tech) == 3:
        c = 3 - a - b
        nodes = np.unique(X[:, c])
        node = nodes[np.argmin(np.abs(nodes - float(x_ref[c])))]
        sel = np.abs(X[:, c] - node) < 1e-9
        _, centre, step = S.CODING[tech][S.factors(tech)[c]]
        plane_real = centre + step * float(node)
        plane_ref_real = centre + step * float(x_ref[c])
    else:
        c = None
        sel = np.ones(len(X), dtype=bool)
    ua, ub = np.unique(X[sel, a]), np.unique(X[sel, b])
    ia, ib = np.searchsorted(ua, X[sel, a]), np.searchsorted(ub, X[sel, b])
    mask = np.zeros((len(ua), len(ub)), dtype=bool)
    mask[ia, ib] = inside[sel]
    lim = C.domain_bounds(tech)

    def edges(u, j):
        e = np.concatenate([[lim[j, 0]], (u[:-1] + u[1:]) / 2.0, [lim[j, 1]]])
        _, centre_j, step_j = S.CODING[tech][S.factors(tech)[j]]
        return centre_j + step_j * e

    return {"edges_a": edges(ua, a), "edges_b": edges(ub, b), "mask": mask, "c": c,
            "plane_real": plane_real, "plane_ref_real": plane_ref_real, "n": int(region["n"])}


def draw_cells(ax, cells, hatch=None, fill=None, outside=None, edge=PALETTE["black"],
               edge_width=0.8, zorder=3):
    Ea, Eb, M = cells["edges_a"], cells["edges_b"], cells["mask"]

    def rect(i, j):
        return [(Ea[i], Eb[j]), (Ea[i + 1], Eb[j]), (Ea[i + 1], Eb[j + 1]), (Ea[i], Eb[j + 1])]
    if outside is not None:
        ax.add_collection(PolyCollection([rect(i, j) for i, j in zip(*np.nonzero(~M))],
                                         facecolors=outside, edgecolors="none", linewidths=0,
                                         zorder=zorder - 0.2))
    if M.any():
        ax.add_collection(PolyCollection([rect(i, j) for i, j in zip(*np.nonzero(M))],
                                         facecolors=fill if fill is not None else "none",
                                         edgecolors=edge if hatch else "none", linewidths=0,
                                         hatch=hatch, zorder=zorder))
        segments = []
        Mp = np.pad(M, 1, constant_values=False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not M[i, j]:
                    continue
                if not Mp[i, j + 1]:
                    segments.append([(Ea[i], Eb[j]), (Ea[i], Eb[j + 1])])
                if not Mp[i + 2, j + 1]:
                    segments.append([(Ea[i + 1], Eb[j]), (Ea[i + 1], Eb[j + 1])])
                if not Mp[i + 1, j]:
                    segments.append([(Ea[i], Eb[j]), (Ea[i + 1], Eb[j])])
                if not Mp[i + 1, j + 2]:
                    segments.append([(Ea[i], Eb[j + 1]), (Ea[i + 1], Eb[j + 1])])
        ax.add_collection(LineCollection(segments, colors=edge, linewidths=edge_width,
                                         zorder=zorder + 0.1))


# ------------------------------------------------------------------------------------------------
# Supplementary figures
# ------------------------------------------------------------------------------------------------
def fig_front_differences(models, relevance_table, folder, name):
    """Fig. S2: predicted differences from the recommendation along each front, with the
    Scheffé-Šidák band."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_2COL, 0.68 * WIDTH_2COL))
    for i, tech in enumerate(S.TECHNOLOGIES):
        sub = relevance_table[relevance_table["Technology"] == tech]
        Dlt = np.column_stack([sub[f"Delta {S.response_column(r)}"].to_numpy(float)
                               for r in S.RESPONSES])
        span = np.ptp(Dlt, axis=0); span[span == 0] = 1.0
        Zs = (Dlt - Dlt.mean(axis=0)) / span
        _, _, vectors = np.linalg.svd(Zs, full_matrices=False)
        score = Zs @ vectors[0]
        if np.corrcoef(score, Dlt[:, 0])[0, 1] < 0 if np.ptp(Dlt[:, 0]) > 0 else False:
            score = -score
        order = np.argsort(score, kind="stable")
        for j, r in enumerate(S.RESPONSES):
            ax = axes[i, j]
            delta = sub[f"Delta {S.response_column(r)}"].to_numpy()[order]
            se = sub[f"SE Delta {r}"].to_numpy()[order]
            det = sub[f"Detectable {r} (simultaneous)"].to_numpy()[order]
            x = np.arange(len(delta))
            model = models[(tech, r)]
            a_r = C.per_response_level(S.ALPHA, len(S.RESPONSES), S.JOINT_COVERAGE)
            crit = math.sqrt(model["p"] * float(stats.f.ppf(1.0 - a_r, model["p"], model["df_resid"])))
            ax.fill_between(x, delta - crit * se, delta + crit * se, color=PALETTE["grey"],
                            alpha=0.30, linewidth=0)
            ax.scatter(x[~det], delta[~det], s=4, c=PALETTE["grey"], edgecolors="none",
                       label="not distinguishable")
            ax.scatter(x[det], delta[det], s=4, c=PALETTE["black"], edgecolors="none",
                       label="distinguishable")
            ax.axhline(0.0, color=PALETTE["black"], lw=0.6)
            if i == len(S.TECHNOLOGIES) - 1:
                ax.set_xlabel("Front solutions (ordered along the front)")
            ax.set_ylabel(f"Δ{r} ({S.RESPONSE_UNITS[r]})")
            panel_label(ax, "ABCDEF"[i * len(S.RESPONSES) + j], tech if j == 0 else "")
    handles = [Line2D([], [], marker="o", ls="none", ms=3, color=PALETTE["black"], label="distinguishable"),
               Line2D([], [], marker="o", ls="none", ms=3, color=PALETTE["grey"], label="not distinguishable")]
    axes[0, 0].legend(handles=handles, fontsize=6.5, loc="best")
    fig.tight_layout(w_pad=1.4, h_pad=1.0)
    save(fig, folder, name)


def fig_region_slices(region, recommended, tech, folder, name):
    """Fig. S3: operating-region grid cells in the planes through the recommendation."""
    x_rec = recommended[tech]["x"]
    r_rec = C.coded_to_real(tech, x_rec.reshape(1, -1))[0]
    k = S.n_factors(tech)
    pairs = list(itertools.combinations(range(k), 2))
    fig, axes = plt.subplots(1, len(pairs), squeeze=False,
                             figsize=(WIDTH_2COL if k == 3 else WIDTH_1COL, 2.45))
    axes = axes[0]

    def fmt(v):
        return f"{v:.2f}".rstrip("0").rstrip(".")

    for ax, (a, b), letter in zip(axes, pairs, "ABC"):
        cells = region_cells_in_plane(region, tech, a, b, x_rec)
        draw_cells(ax, cells, fill=TECH_COLOUR[tech], outside="#EDEDED", edge=PALETTE["black"],
                   edge_width=0.5)
        ax.scatter([r_rec[a]], [r_rec[b]], marker="*", s=55, c="white", edgecolors=PALETTE["black"],
                   linewidths=0.6, zorder=6, clip_on=False)
        xa, xb = S.factors(tech)[a], S.factors(tech)[b]
        ax.set_xlabel(S.FACTOR_LABELS[tech][xa])
        ax.set_ylabel(S.FACTOR_LABELS[tech][xb])
        ax.set_xlim(cells["edges_a"][0], cells["edges_a"][-1])
        ax.set_ylim(cells["edges_b"][0], cells["edges_b"][-1])
        if cells["c"] is not None:
            xc = S.factors(tech)[cells["c"]]
            title = (f"{tech}, {S.FACTOR_NAMES[tech][xc]} = {fmt(cells['plane_real'])}"
                     f"{S.unit_text(tech, xc, figure=True)}")
            if abs(cells["plane_real"] - cells["plane_ref_real"]) > 5e-3:
                title += f"\n(grid plane nearest to {fmt(cells['plane_ref_real'])})"
            ax.set_title(title, fontsize=7)
        else:
            ax.set_title(f"{tech}, whole domain", fontsize=7)
        if len(pairs) > 1:
            panel_label(ax, letter, dx=-0.18, dy=1.04)
    handles = [Patch(facecolor="#EDEDED", edgecolor="none", label="outside the region"),
               Patch(facecolor=TECH_COLOUR[tech], edgecolor=PALETTE["black"], lw=0.5,
                     label="robust region (grid cells)"),
               Line2D([], [], marker="*", color="white", markeredgecolor=PALETTE["black"],
                      markersize=7, lw=0, label="recommended condition")]
    fig.tight_layout(rect=(0.0, 0.12 if k == 3 else 0.18, 1.0, 1.0))
    fig.legend(handles=handles, loc="lower center", ncol=3 if k == 3 else 2, fontsize=6.5, frameon=False)
    save(fig, folder, name)


def fig_specification(summaries, folder, name):
    """Fig. S1: non-dominated grid sets under the alternative model specifications."""
    from models import FINAL, REFERENCE
    order = ["Full quadratic", FINAL, REFERENCE, "PRESS-guided"]
    colours = {"Full quadratic": PALETTE["grey"], FINAL: PALETTE["vermilion"],
               REFERENCE: PALETTE["blue"], "PRESS-guided": PALETTE["green"]}
    markers = {"Full quadratic": "o", FINAL: "s", REFERENCE: "^", "PRESS-guided": "D"}
    labels = {"Full quadratic": "Full quadratic", FINAL: "Final (hierarchical elimination)",
              REFERENCE: "Reference specification (earlier analysis)", "PRESS-guided": "PRESS-guided"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 0.42 * WIDTH_2COL))
    for ax, tech in zip(axes, S.TECHNOLOGIES):
        for label in order:
            summary = summaries.get((tech, label))
            if summary is None:
                continue
            Y = summary["Y_nd"]
            ax.scatter(Y[:, 0] * S.PRESENTATION_FACTOR["YR"], Y[:, 1], s=9,
                       facecolors="none" if label != FINAL else colours[label],
                       edgecolors=colours[label], linewidths=0.6, marker=markers[label],
                       label=labels[label], alpha=0.85)
        ax.set_xlabel(S.RESPONSE_LABELS["YR"])
        ax.set_ylabel(S.RESPONSE_LABELS["WAC"])
        panel_label(ax, "A" if tech == "HWE" else "B", tech)
        ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    save(fig, folder, name)


# ------------------------------------------------------------------------------------------------
# Main figures
# ------------------------------------------------------------------------------------------------
def fig_surfaces(models, designs, folder, name):
    """Fig. 2: predicted response surfaces (HWE: temperature-pH at the central ratio)."""
    fig, axes = plt.subplots(len(S.TECHNOLOGIES), len(S.RESPONSES), figsize=(WIDTH_2COL, 0.62 * WIDTH_2COL))
    for i, tech in enumerate(S.TECHNOLOGIES):
        xa, xb = dominant_factors(models, tech)
        ia, ib = S.factors(tech).index(xa), S.factors(tech).index(xb)
        lim = C.domain_bounds(tech)
        A, B = np.meshgrid(np.linspace(lim[ia, 0], lim[ia, 1], S.N_CONTOUR),
                           np.linspace(lim[ib, 0], lim[ib, 1], S.N_CONTOUR), indexing="ij")
        P = np.zeros((A.size, S.n_factors(tech))); P[:, ia] = A.ravel(); P[:, ib] = B.ravel()
        RA = C.coded_to_real(tech, P)[:, ia].reshape(A.shape)
        RB = C.coded_to_real(tech, P)[:, ib].reshape(A.shape)
        data = designs[tech]
        for j, r in enumerate(S.RESPONSES):
            ax = axes[i, j]
            Z = C.predict(models[(tech, r)], P).reshape(A.shape) * S.PRESENTATION_FACTOR[r]
            levels = MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]).tick_values(Z.min(), Z.max())
            fill = ax.contourf(RA, RB, Z, levels=levels, cmap="viridis")
            inner = levels[(levels > Z.min()) & (levels < Z.max())]
            lines = ax.contour(RA, RB, Z, levels=inner[::2], colors="white", linewidths=0.35)
            ax.clabel(lines, inline=True, inline_spacing=2, fontsize=6.5, fmt="%g")
            runs = data[[S.CODING[tech][xa][0], S.CODING[tech][xb][0]]].to_numpy(float)
            ax.scatter(runs[:, 0], runs[:, 1], s=8, facecolors="none", edgecolors="white",
                       linewidths=0.5, clip_on=False, zorder=5)
            ax.set_xlabel(S.FACTOR_LABELS[tech][xa])
            ax.set_ylabel(S.FACTOR_LABELS[tech][xb] if j == 0 else "")
            if j > 0:
                ax.set_yticklabels([])
            bar = fig.colorbar(fill, ax=ax, fraction=0.046, pad=0.03, ticks=levels[::2])
            bar.ax.tick_params(labelsize=6.5)
            bar.set_label(S.RESPONSE_LABELS[r], fontsize=7)
            panel_label(ax, "ABCDEF"[i * len(S.RESPONSES) + j], tech if j == 0 else "")
    fig.tight_layout(w_pad=0.9, h_pad=1.4)
    save(fig, folder, name, tiff=True)


def common_profiles(fronts):
    """Ternary performance profiles: min-max normalisation with the extrema of both fronts."""
    factor = np.array([S.PRESENTATION_FACTOR[r] for r in S.RESPONSES])
    physical = {t: np.asarray(fronts[t]["Y"], dtype=float) * factor for t in S.TECHNOLOGIES}
    allY = np.vstack(list(physical.values()))
    bounds = np.column_stack([allY.min(axis=0), allY.max(axis=0)])
    out = {}
    for t, Y in physical.items():
        z = np.clip((Y - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]), 0, 1)
        total = z.sum(axis=1)
        valid = total > 1e-14
        out[t] = {"xy": barycentric(z[valid] / total[valid, None]), "bounds": bounds.copy()}
    return out


def fig_fronts(fronts, recommended, folder, name):
    """Fig. 3: pairwise projections of both fronts (with USAE insets) and ternary profiles."""
    factor = np.array([S.PRESENTATION_FACTOR[r] for r in S.RESPONSES])

    def usae_inset(ax, a, b, location):
        Yu = fronts["USAE"]["Y"] * factor
        pts = np.column_stack([Yu[:, a], Yu[:, b]])
        inset = inset_axes(ax, width="100%", height="100%", loc="lower left", borderpad=0,
                           bbox_to_anchor=location, bbox_transform=ax.transAxes)
        inset.set_facecolor("white")
        inset.set_zorder(6)
        inset.scatter(pts[:, 0], pts[:, 1], s=4, color=TECH_COLOUR["USAE"], alpha=0.55, edgecolors="none")
        if thin_projection(pts):
            o = np.argsort(pts[:, 0])
            inset.plot(pts[o, 0], pts[o, 1], lw=0.7, color=TECH_COLOUR["USAE"])
        sel = recommended["USAE"]
        inset.scatter([sel["Y"][a] * factor[a]], [sel["Y"][b] * factor[b]], marker="*", s=30,
                      color="white", edgecolors=PALETTE["black"], linewidths=0.5, zorder=5)
        inset.margins(x=0.08, y=0.10)
        step = {"YR": 0.05, "WAC": 0.25, "SOL": 0.05}
        inset.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step[S.RESPONSES[a]]))
        inset.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step[S.RESPONSES[b]]))
        inset.tick_params(labelsize=6.5, length=2, pad=1.5)
        inset.set_title("USAE, expanded", fontsize=6.5, pad=2)
        for side in inset.spines.values():
            side.set_linewidth(0.5)

    fig = plt.figure(figsize=(WIDTH_2COL, 0.58 * WIDTH_2COL))
    axes = [fig.add_subplot(2, 2, k + 1) for k in range(3)]
    ax_t = fig.add_subplot(2, 2, 4)
    locations = ((0.15, 0.13, 0.33, 0.36), (0.16, 0.60, 0.30, 0.30), (0.15, 0.13, 0.38, 0.36))
    for ax, (a, b), letter, loc in zip(axes, [(0, 1), (0, 2), (1, 2)], "ABC", locations):
        for tech in S.TECHNOLOGIES:
            Y = fronts[tech]["Y"] * factor
            ax.scatter(Y[:, a], Y[:, b], s=4, color=TECH_COLOUR[tech], alpha=0.45,
                       edgecolors="none", label=tech)
            pts = np.column_stack([Y[:, a], Y[:, b]])
            if thin_projection(pts):
                o = np.argsort(pts[:, 0])
                ax.plot(pts[o, 0], pts[o, 1], lw=0.8, color=TECH_COLOUR[tech], alpha=0.9)
            sel = recommended[tech]
            ax.scatter([sel["Y"][a] * factor[a]], [sel["Y"][b] * factor[b]], marker="*", s=48,
                       color="white", edgecolors=PALETTE["black"], linewidths=0.6, zorder=5)
        ax.set_xlabel(S.RESPONSE_LABELS[S.RESPONSES[a]])
        ax.set_ylabel(S.RESPONSE_LABELS[S.RESPONSES[b]])
        panel_label(ax, letter)
        usae_inset(ax, a, b, loc)
    handles = [Line2D([], [], marker="o", ls="none", ms=3.5, color=TECH_COLOUR[t], label=t)
               for t in S.TECHNOLOGIES]
    handles.append(Line2D([], [], marker="*", ls="none", ms=7, markerfacecolor="white",
                          markeredgecolor=PALETTE["black"], markeredgewidth=0.6,
                          label="equal-weight\nrecommendation"))
    axes[2].legend(handles=handles, fontsize=7, loc="upper right", handletextpad=0.4)
    profiles = common_profiles(fronts)
    for tech in S.TECHNOLOGIES:
        P = profiles[tech]["xy"]
        ax_t.scatter(P[:, 0], P[:, 1], s=6, color=TECH_COLOUR[tech], alpha=0.9, edgecolors="none", zorder=5)
        bounds = profiles[tech]["bounds"]
        z = (np.asarray(recommended[tech]["Y"]) * factor - bounds[:, 0]) / np.diff(bounds, axis=1).ravel()
        p = barycentric(z.reshape(1, -1))
        ax_t.scatter(p[:, 0], p[:, 1], marker="*", s=48, facecolors="none",
                     edgecolors=PALETTE["black"], linewidths=0.6, zorder=4)
        centre = P.mean(axis=0)
        left = tech != S.TECHNOLOGIES[0]
        ax_t.annotate(tech, xy=(centre[0], centre[1]), xytext=(-8, -2) if left else (7, 4),
                      textcoords="offset points", fontsize=7, ha="right" if left else "left",
                      color=TECH_COLOUR[tech], zorder=6)
    ternary_frame(ax_t)
    panel_label(ax_t, "D")
    fig.tight_layout(w_pad=1.4, h_pad=1.2)
    save(fig, folder, name, tiff=True)


def ternary_surface(ax, W, values, cmap, levels=12, isolines=True, extend="both"):
    """Filled contours over the simplex by triangulation of the weight nodes."""
    P = barycentric(W)
    tri = Triangulation(P[:, 0], P[:, 1])
    lo, hi = float(np.min(values)), float(np.max(values))
    margin = max((hi - lo) * 1e-3, 1e-9, 1e-6 * max(abs(lo), abs(hi)))
    fill = ax.tricontourf(tri, values, levels=np.linspace(lo - margin, hi + margin, levels + 1),
                          cmap=cmap, extend=extend)
    if isolines and hi - lo > 0:
        ax.tricontour(tri, values, levels=6, colors="white", linewidths=0.3, alpha=0.75)
    return fill


def fig_preference_maps(pmap, folder, name, min_variation=0.05):
    """Fig. 4: recommended value of the factors that move across the simplex (5th-95th
    percentile spread >= 5 % of the factor range): HWE pH and USAE amplitude."""
    panels = []
    for tech in S.TECHNOLOGIES:
        table = pmap[tech]["table"]
        widths = C.domain_widths(tech)
        for j, x in enumerate(S.factors(tech)):
            values = table[S.factor_column(tech, x)].to_numpy(float)
            p5, p95 = np.percentile(values, [5, 95])
            panels.append({"tech": tech, "x": x, "values": values,
                           "variation": float(p95 - p5) / widths[j], "W": pmap[tech]["W"]})
    chosen = []
    for tech in S.TECHNOLOGIES:
        cand = sorted([p for p in panels if p["tech"] == tech], key=lambda p: -p["variation"])
        chosen.extend([p for p in cand if p["variation"] >= min_variation][:2] or cand[:1])
    cols = min(2, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    width = WIDTH_2COL if cols == 2 else WIDTH_1COL
    fig, axes = plt.subplots(rows, cols, figsize=(width, 0.92 * width * rows / max(cols, 1)), squeeze=False)
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    for ax, panel, letter in zip(axes.ravel(), chosen, "ABCDEF"):
        fill = ternary_surface(ax, panel["W"], panel["values"], "viridis", isolines=False, extend="neither")
        ternary_frame(ax, {"YR": "YR weight", "WAC": "WAC weight", "SOL": "SOL weight"})
        bar = fig.colorbar(fill, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=26)
        lo, hi = float(np.min(panel["values"])), float(np.max(panel["values"]))
        ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(lo, hi)
        bar.set_ticks([m for m in ticks if lo - 1e-9 <= m <= hi + 1e-9])
        bar.ax.tick_params(labelsize=6.5)
        bar.set_label(S.FACTOR_LABELS[panel["tech"]][panel["x"]], fontsize=7)
        for label, weights in S.SCENARIOS.items():
            w = np.array(weights, dtype=float); w = w / w.sum()
            p = barycentric(w.reshape(1, -1))[0]
            marker = "*" if label == "1:1:1" else "o"
            ax.scatter([p[0]], [p[1]], marker=marker, s=42 if marker == "*" else 14, color="white",
                       edgecolors=PALETTE["black"], linewidths=0.55, zorder=6)
            text = ax.text(p[0] + 0.035, p[1] + 0.012, label, fontsize=6.5, color=PALETTE["black"],
                           ha="left", va="bottom", zorder=7)
            text.set_path_effects([matplotlib.patheffects.withStroke(linewidth=1.8, foreground="white")])
        panel_label(ax, letter, panel["tech"], dy=1.0)
    fig.tight_layout(w_pad=1.0, h_pad=0.6)
    save(fig, folder, name, tiff=True)


def fig_acceptability(acceptability, folder, name, max_cells=6):
    """Fig. 5: acceptability of the operational cells under uniform weights."""
    main = acceptability[acceptability["Distribution"] == S.MAIN_SMAA_DISTRIBUTION]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_2COL, 0.48 * WIDTH_2COL), sharex=True)
    for ax, tech, letter in zip(axes, S.TECHNOLOGIES, "AB"):
        sub = main[main["Technology"] == tech].sort_values("Acceptability", ascending=False).copy()
        top = sub.head(max_cells).copy()
        rest = float(sub.iloc[max_cells:]["Acceptability (%)"].sum())
        k, xs = S.n_factors(tech), S.factors(tech)

        def interval_text(row, x):
            base = f"{S.FACTOR_NAMES[tech][x]} "
            lo = float(row[base + "lower" + S.unit_suffix(tech, x)])
            hi = float(row[base + "upper" + S.unit_suffix(tech, x)])
            if S.FACTOR_NAMES[tech][x] == "pH":
                return f"pH {lo:.1f}–{hi:.1f}"
            return f"{lo:g}–{hi:g}{S.unit_text(tech, x, figure=True)}"

        intervals = [[interval_text(row, x) for x in xs] for _, row in top.iterrows()]
        varies = [len({iv[j] for iv in intervals}) > 1 for j in range(k)]
        if not any(varies):
            varies = [True] * k
        labels = ["; ".join(iv[j] for j in range(k) if varies[j]) for iv in intervals]
        fixed = ", ".join(intervals[0][j] for j in range(k) if not varies[j]) if intervals else ""
        axis_name = " / ".join(S.FACTOR_NAMES[tech][xs[j]] for j in range(k) if varies[j])
        axis_label = f"{axis_name} interval" + (f" ({fixed})" if fixed else "")
        values = top["Acceptability (%)"].to_list()
        errors = top["Monte Carlo 95% half-width (percentage points)"].to_list()
        colours = [TECH_COLOUR[tech]] * len(top)
        if rest > 1e-9:
            labels.append("Other operational cells")
            values.append(rest)
            p = rest / 100.0
            errors.append(100.0 * 1.96 * math.sqrt(p * (1.0 - p) / S.N_SMAA))
            colours.append(PALETTE["grey"])
        order = np.arange(len(values))[::-1]
        ax.barh(order, values, xerr=errors, color=colours, edgecolor="none",
                error_kw={"ecolor": PALETTE["black"], "elinewidth": 0.55, "capsize": 1.5})
        ax.set_yticks(order)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_ylabel(axis_label, fontsize=7)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Preference acceptability (%)")
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.45)
        ax.set_axisbelow(True)
        for y, v, e in zip(order, values, errors):
            ax.text(min(v + e + 1.5, 93.0), y, f"{v:.1f}", va="center", ha="left", fontsize=6.5)
        panel_label(ax, letter, tech, dx=-0.02, dy=1.02)
    fig.tight_layout(w_pad=1.6)
    save(fig, folder, name, tiff=True)


def _region_panel(fig, ax, models, recommended, designs, tech, n, region):
    """Desirability loss, joint prediction bound and region cells in the plane of the two
    dominant factors through the recommendation; returns the panel label and legend handles."""
    weights = S.SCENARIOS["1:1:1"]
    xa, xb = dominant_factors(models, tech)
    ia, ib = S.factors(tech).index(xa), S.factors(tech).index(xb)
    if S.n_factors(tech) == 3:
        ic = 3 - ia - ib
        xc = S.factors(tech)[ic]
    else:
        ic, xc = None, None
    x_rec = recommended[tech]["x"]
    D_rec = float(recommended[tech]["D"])
    lim = C.domain_bounds(tech)
    A, B = np.meshgrid(np.linspace(lim[ia, 0], lim[ia, 1], n), np.linspace(lim[ib, 0], lim[ib, 1], n),
                       indexing="ij")
    P = np.tile(np.asarray(x_rec, dtype=float), (A.size, 1))
    P[:, ia] = A.ravel(); P[:, ib] = B.ravel()
    RA = C.coded_to_real(tech, P)[:, ia].reshape(A.shape)
    RB = C.coded_to_real(tech, P)[:, ib].reshape(A.shape)
    D = C.desirability_at(models, tech, P, weights)[2]
    loss = (1.0 - D / max(D_rec, 1e-12)).reshape(A.shape) * 100.0
    # sign of the continuous margin equals the joint-prediction-bound criterion
    a_ind = C.per_response_level(S.ALPHA, len(S.RESPONSES), S.JOINT_COVERAGE)
    margin = np.full(len(P), np.inf)
    for r in S.RESPONSES:
        model = models[(tech, r)]
        L, _ = S.DESIRABILITY_LIMITS[tech][r]
        mean = C.predict(model, P)
        se = np.sqrt(C.prediction_variance(model, P, new_observation=True))
        t = float(stats.t.ppf(1.0 - a_ind, model["df_resid"]))
        margin = np.minimum(margin, (mean - t * se - L) / se)
    margin = margin.reshape(A.shape)
    fill = ax.contourf(RA, RB, loss, levels=np.arange(0.0, 25.0 + 1e-9, 2.5), cmap="YlGnBu_r", extend="max")
    ax.contour(RA, RB, loss, levels=[100.0 * p for p in S.LOSSES], colors=PALETTE["black"],
               linewidths=[0.6, 1.2, 0.6], linestyles=["dotted", "solid", "dashed"])
    if np.nanmin(margin) < 0.0 < np.nanmax(margin):
        ax.contour(RA, RB, margin, levels=[0.0], colors=[PALETTE["vermilion"]], linewidths=1.1)
    matplotlib.rcParams["hatch.color"] = PALETTE["black"]
    matplotlib.rcParams["hatch.linewidth"] = 0.5
    cells = region_cells_in_plane(region, tech, ia, ib, x_rec)
    draw_cells(ax, cells, hatch="//////", edge=PALETTE["black"], edge_width=0.5, zorder=3)
    data = designs[tech]
    ax.scatter(data[S.CODING[tech][xa][0]], data[S.CODING[tech][xb][0]], s=7, facecolors="none",
               edgecolors=PALETTE["grey"], linewidths=0.5, clip_on=False)
    r_rec = C.coded_to_real(tech, np.asarray(x_rec).reshape(1, -1))[0]
    ax.scatter([r_rec[ia]], [r_rec[ib]], marker="*", s=55, color="white", edgecolors=PALETTE["black"],
               linewidths=0.7, zorder=6, clip_on=False)
    ax.set_xlabel(S.FACTOR_LABELS[tech][xa])
    ax.set_ylabel(S.FACTOR_LABELS[tech][xb])
    for set_lim, v in ((ax.set_xlim, RA), (ax.set_ylim, RB)):
        lo, hi = float(np.min(v)), float(np.max(v))
        set_lim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    bar = fig.colorbar(fill, ax=ax, fraction=0.046, pad=0.03, ticks=np.arange(0, 26, 5))
    bar.ax.tick_params(labelsize=6.5)
    bar.set_label("Relative desirability loss (%)", fontsize=7)
    handles = [Line2D([], [], color=PALETTE["vermilion"], lw=1.1, label="joint prediction bound"),
               Line2D([], [], color=PALETTE["black"], lw=0.6, ls="dotted", label="5 % loss"),
               Line2D([], [], color=PALETTE["black"], lw=1.2, label="10 % loss"),
               Line2D([], [], color=PALETTE["black"], lw=0.6, ls="dashed", label="15 % loss"),
               Patch(facecolor="none", edgecolor=PALETTE["black"], hatch="//////", lw=0.5,
                     label="robust region (grid cells)"),
               Line2D([], [], marker="*", color="white", markeredgecolor=PALETTE["black"],
                      markersize=7, lw=0, label="recommended")]
    if xc is None:
        label = f"{tech}, whole domain"
    else:
        value = (f"{r_rec[ic]:g}{S.unit_text(tech, xc, figure=True)}"
                 if S.FACTOR_NAMES[tech][xc] != "pH" else f"pH {r_rec[ic]:g}")
        label = f"{tech}, slice at {value}"
    return label, handles


def fig_relevance_region(models, recommended, designs, relevance_summary, regions, folder, name, n=241):
    """Fig. 6: (A) front range / average detectability threshold; (B, C) operating region."""
    fig = plt.figure(figsize=(WIDTH_2COL, 0.38 * WIDTH_2COL))
    grid = fig.add_gridspec(1, 3, width_ratios=[0.72, 1.0, 1.0])
    ax = fig.add_subplot(grid[0, 0])
    x = np.arange(len(S.RESPONSES))
    for k, tech in enumerate(S.TECHNOLOGIES):
        ratio = []
        for r in S.RESPONSES:
            row = relevance_summary[(relevance_summary["Technology"] == tech) &
                                    (relevance_summary["Response"] == r)].iloc[0]
            ratio.append(float(row["Front range"]) / float(row["Minimum detectable difference (simultaneous)"]))
        bars = ax.bar(x + (k - 0.5) * 0.36, ratio, 0.36, color=TECH_COLOUR[tech], edgecolor="none", label=tech)
        for bar, v in zip(bars, ratio):
            ax.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v), textcoords="offset points",
                        xytext=(0, 1.5), ha="center", fontsize=6.5)
    ax.axhline(1.0, color=PALETTE["black"], lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(S.RESPONSES)
    ax.set_ylabel("Front range / average\ndetectability threshold")
    ax.legend(fontsize=6.5)
    panel_label(ax, "A")
    handles = None
    for k, (tech, letter) in enumerate(zip(S.TECHNOLOGIES, "BC")):
        ax = fig.add_subplot(grid[0, k + 1])
        label, h = _region_panel(fig, ax, models, recommended, designs, tech, n, regions[tech])
        handles = handles or h
        panel_label(ax, letter, label)
    fig.tight_layout(w_pad=1.3, rect=(0.0, 0.14, 1.0, 1.0))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.62, 0.0), ncol=3,
               fontsize=6.5, frameon=False, handletextpad=0.4, columnspacing=1.2)
    save(fig, folder, name, tiff=True)


def fig_validation(validation, descriptive, welch, folder, name):
    """Fig. 7: means, SDs and individual extractions of HWE-OPT and USAE-OPT."""
    order = list(S.VALIDATION_TREATMENTS)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_15COL, 0.42 * WIDTH_15COL))
    for ax, r, letter in zip(axes, S.RESPONSES, "ABC"):
        means, sds, maxima = [], [], []
        for t in order:
            row = descriptive[descriptive["Treatment"] == t]
            means.append(float(row[f"{r} mean ({S.RESPONSE_UNITS[r]})"].iloc[0]))
            sds.append(float(row[f"{r} SD"].iloc[0]))
        colours = [TECH_COLOUR["HWE" if t.startswith("HWE") else "USAE"] for t in order]
        x = np.arange(len(order))
        ax.bar(x, means, 0.58, yerr=sds, capsize=2.4, color=colours, edgecolor="none",
               error_kw={"elinewidth": 0.7, "capthick": 0.7, "zorder": 3})
        for xi, t in enumerate(order):
            pts = validation[validation["treatment"] == t][r].to_numpy(float) * S.PRESENTATION_FACTOR[r]
            offsets = np.array(sorted((1 if k % 2 == 0 else -1) * (0.10 + 0.065 * (k // 2))
                                      for k in range(len(pts))))
            ax.scatter(np.full(len(pts), xi) + offsets, pts, s=10, facecolors="white",
                       edgecolors=PALETTE["black"], linewidths=0.55, zorder=4)
            maxima.append(float(np.max(pts)))
        top = max(max(np.array(means) + np.array(sds)), max(maxima))
        p_holm = float(welch.loc[welch["Response"] == r, "p-value (Holm, three responses)"].iloc[0])
        y_c = top * 1.06
        ax.plot([0, 0, 1, 1], [y_c - 0.025 * top, y_c, y_c, y_c - 0.025 * top],
                color=PALETTE["black"], lw=0.6, clip_on=False)
        ax.text(0.5, y_c + 0.012 * top, p_text(p_holm), ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=0, ha="center", fontsize=7)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(S.RESPONSE_LABELS[r])
        ax.set_ylim(0, top * 1.24)
        if S.RESPONSE_UNITS[r] == "%" and ax.get_ylim()[1] > 100:
            ax.set_yticks(np.arange(0, 101, 20))
        panel_label(ax, letter)
    fig.tight_layout(w_pad=1.6)
    save(fig, folder, name, tiff=True)
