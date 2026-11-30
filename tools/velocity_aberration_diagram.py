"""
Diagram of how the East component of the velocity-aberration shift rotates the position angle,
dPA ~ (beta . e) tan(dec). Aberration moves the apparent position by beta_perp, the part of beta = v/c
perpendicular to the line of sight, whose East component is beta . e; meridians converge toward the
pole, so moving a field East by s turns its local North by s tan(dec) while the detector keeps its
orientation. Figure for the attitude model verification report and docs/attitude_model/README.md.

Usage:
  python tools/velocity_aberration_diagram.py -o docs/attitude_model

"""

import argparse
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np

# chart chrome and palette (same as boresight_offset_diagram.py)
INK = "#0b0b0b"
INK2 = "#52514e"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
PURPLE = "#6250d6"
BLUE_LIGHT = "#cde2fb"


def plot_velocity_aberration_diagram(outdir, dec=40.0, shift=0.45, pa=25.0):
    """Three-panel diagram: the aberration shift on the sky, and the meridian convergence behind
    dPA ~ (beta . e) tan(dec).

    Args:
        outdir (str):
            Output directory
        dec (float):
            Declination of the target field (deg) used for the sketch
        shift (float):
            East shift s = beta . e drawn in panels (a) and (c), in units of the sphere radius (exaggerated)
        pa (float):
            Position angle of the detector +Y axis at the catalog position (deg, East of North)
    """
    d = np.radians(dec)
    R = 1 / np.tan(d)  # slant length of the tangent cone, from the circle of tangency to the apex
    phi = shift / R  # angle between the meridians on the developed cone = dPA
    # panel limits (data units); each column's width is set to its panel's x/y extent, so the equal-aspect
    # panels fill their columns and the figure has no dead space between them
    # panel (b) gets extra vertical room so that its sketch is drawn smaller and its column is narrower
    xlims = [(-1.0, 1.65), (-1.12, 1.2), (-1.0, 0.72)]
    ylims = [(-2.35, 2.65), (-0.85, 1 / np.sin(d) + 0.5), (-1.25, R + 0.5)]
    ratios = [(x[1] - x[0]) / (y[1] - y[0]) for x, y in zip(xlims, ylims)]
    height = 6.6
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(0.95 * height * sum(ratios) + 0.6, height),
                                        gridspec_kw=dict(width_ratios=ratios))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98, wspace=0.06)
    fig.patch.set_facecolor(SURFACE)
    # captions are wrapped here, at a width set per panel, so edits to their text cannot widen the figure;
    # a blank line separates paragraphs, and non-breaking spaces keep expressions on one line
    wrap = lambda text, width: "\n\n".join(textwrap.fill(par, width, break_on_hyphens=False)
                                            for par in text.split("\n\n"))
    for ax in (ax0, ax1, ax2):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor(SURFACE)
    arrow = lambda ax, p, q, c, lw=2.0, style="-|>": ax.annotate(
        "", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=c, lw=lw, shrinkA=0, shrinkB=0))
    arc = lambda ax, c, r, a0, a1, **kw: ax.plot(c[0] + r * np.cos(np.linspace(a0, a1, 40)),
                                                 c[1] + r * np.sin(np.linspace(a0, a1, 40)), **kw)

    # (a) the aberration shift. Top: side view of the line of sight s and beta = v/c; the apparent direction
    # moves toward beta by beta_perp = beta - (beta . s) s, of length beta sin(theta). Bottom: the same shift
    # on the sky at the field; its East component is beta_perp . e = beta . e because e is perpendicular to s.
    a_s, theta = np.radians(70.0), np.radians(55.0)
    shat = np.array([np.cos(a_s), np.sin(a_s)])
    bhat = np.array([np.cos(a_s - theta), np.sin(a_s - theta)])
    beta = 0.55 / np.sin(theta) * bhat  # side-view scale: |beta_perp| = 0.55
    bperp = beta - (beta @ shat) * shat
    O = np.array([-0.62, 0.5])
    S = O + 1.55 * shat
    ax0.plot(*np.c_[O, S + 0.15 * shat], color=INK2, lw=1)
    g = (S + bperp - O) / np.linalg.norm(S + bperp - O)
    ax0.plot(*np.c_[O, S + bperp + 0.15 * g], color=INK2, lw=1, ls="--")
    arrow(ax0, O, O + beta, SERIES[0], 2.2)
    ax0.text(*(O + beta + [0.05, 0]), "β = v/c", color=INK, fontsize=10, ha="left", va="center")
    arc(ax0, O, 0.32, a_s - theta, a_s, color=INK, lw=1.1)
    ax0.text(*(O + 0.42 * np.array([np.cos(a_s - theta / 2), np.sin(a_s - theta / 2)])), "θ", color=INK,
             fontsize=11, ha="center", va="center")
    ax0.plot(*np.c_[S, S + beta], color=SERIES[0], lw=1.2, ls="--")
    ax0.plot(*np.c_[S + bperp, S + beta], color=SERIES[0], lw=1.0, ls=":")
    arrow(ax0, S, S + bperp, SERIES[1], 2.4)
    sq, nperp = 0.07, bperp / np.linalg.norm(bperp)
    ax0.plot(*np.c_[S + sq * nperp, S + sq * nperp + sq * shat, S + sq * shat], color=INK, lw=1)
    ax0.plot(*O, "s", ms=7, color=PURPLE)
    ax0.text(O[0] - 0.05, O[1] - 0.06, "Roman", color=INK, fontsize=10, ha="right", va="top")
    ax0.plot(*S, "*", ms=16, color=SERIES[1], mec=SURFACE, mew=1, zorder=5)
    ax0.plot(*(S + bperp), "*", ms=16, mfc=SURFACE, mec=SERIES[1], mew=1.3, zorder=5)
    ax0.text(S[0] - 0.07, S[1] + 0.03, "catalog\ndirection ŝ", color=INK, fontsize=9.5, ha="right",
             va="bottom")
    ax0.text(*(S + bperp + [0.08, 0.02]), "apparent direction", color=INK, fontsize=9.5, ha="left",
             va="bottom")
    ax0.text(0.33, 1.42, "β⊥ = β − (β · ŝ) ŝ\n|β⊥| = β sin θ", color=INK, fontsize=10, ha="left", va="top")
    ax0.text(-0.95, 2.45, "Line of sight and velocity (side view)", color=INK2, fontsize=9.5, ha="left",
             va="bottom")

    sky = 2.0 * np.array([-shift, -0.45 * shift])  # beta_perp on the sky: East (left) and a little South
    C = np.array([0.55, -0.3])
    ax0.text(-0.95, 0.12, "On the sky at the target field (N up, E left)", color=INK2, fontsize=9.5, ha="left",
             va="bottom")
    ax0.plot(*np.c_[C, C + [sky[0], 0], C + sky], color=SERIES[1], lw=1.4, ls="--")
    arrow(ax0, C, C + sky, SERIES[1], 2.4)
    ax0.plot(*C, "*", ms=16, color=SERIES[1], mec=SURFACE, mew=1, zorder=5)
    ax0.plot(*(C + sky), "*", ms=16, mfc=SURFACE, mec=SERIES[1], mew=1.3, zorder=5)
    ax0.text(C[0] + sky[0] / 2, C[1] + 0.05, "β · ê", color=INK, fontsize=11, ha="center", va="bottom")
    ax0.text(C[0] + sky[0] - 0.06, C[1] + sky[1] / 2, "β · n̂", color=INK, fontsize=10, ha="right",
             va="center")
    ax0.text(C[0] + sky[0] / 2 + 0.05, C[1] + sky[1] / 2 - 0.08, "β⊥", color=INK, fontsize=10, ha="left",
             va="top")
    ax0.text(C[0] + 0.07, C[1] + 0.02, "catalog", color=INK, fontsize=9.5, ha="left", va="center")
    ax0.text(C[0] + sky[0] + 0.06, C[1] + sky[1] - 0.06, "apparent", color=INK, fontsize=9.5, ha="left",
             va="top")
    c = np.array([0.9, -0.95])  # sky compass
    arrow(ax0, c, c + [0, 0.22], INK2, 1.2)
    arrow(ax0, c, c + [-0.22, 0], INK2, 1.2)
    ax0.text(*(c + [0, 0.25]), "N", color=INK2, fontsize=10, ha="center", va="bottom")
    ax0.text(*(c + [-0.25, 0]), "E", color=INK2, fontsize=10, ha="right", va="center")
    ax0.text(-0.95, -1.2, wrap("(a) Aberration moves the apparent direction toward Roman's velocity by β⊥, the "
                               "part of β perpendicular to the line of sight. On the sky, its East component is "
                               "β⊥ · ê = β · ê, because ê ⊥ ŝ.\n\n"
                               "Roman orbits the Sun–Earth L2 point with a barycentric speed v ~ 30 km/s, "
                               "so β = v/c ~ 10⁻⁴ rad ~ 20″.", 44),
             color=INK2, fontsize=10, ha="left", va="top")
    ax0.set_xlim(*xlims[0])
    ax0.set_ylim(*ylims[0])

    # (b) meridional cross-section: the cone tangent to the sphere along the declination circle
    T = np.array([np.cos(d), np.sin(d)])
    A = np.array([0.0, 1 / np.sin(d)])
    th = np.linspace(-0.35, np.pi + 0.35, 200)
    ax1.plot(np.cos(th), np.sin(th), color=AXIS, lw=1.2)
    ax1.fill([A[0], T[0], -T[0]], [A[1], T[1], T[1]], color=BLUE_LIGHT, alpha=0.6, lw=0, zorder=0)
    ax1.plot([-T[0], A[0], T[0]], [T[1], A[1], T[1]], color=SERIES[0], lw=1.8)
    ax1.plot([-T[0], T[0]], [T[1], T[1]], color=INK2, lw=1, ls=":")
    ax1.plot([-1.1, 1.1], [0, 0], color=AXIS, lw=1, ls="--")
    ax1.plot([0, 0], [-0.25, A[1] + 0.12], color=INK2, lw=1)
    ax1.plot([0, T[0]], [0, T[1]], color=INK2, lw=1)
    sq = 0.07
    ax1.plot(*np.c_[T - sq * T, T - sq * T + sq * (A - T) / R, T + sq * (A - T) / R], color=INK, lw=1)
    arc(ax1, (0, 0), 0.3, 0, d, color=INK, lw=1.2)
    ax1.text(0.33 * np.cos(d / 2), 0.33 * np.sin(d / 2), "δ", color=INK, fontsize=12, ha="left", va="center")
    ax1.plot(*T, "*", ms=16, color=SERIES[1], mec=SURFACE, mew=1, zorder=5)
    ax1.text(T[0] + 0.06, T[1] - 0.02, "target\nfield", color=INK, fontsize=10, ha="left", va="top")
    ax1.plot(0, 1, "o", ms=6, color=INK2)
    ax1.text(-0.05, 1.0, "pole", color=INK2, fontsize=9.5, ha="right", va="center")
    ax1.plot(*A, "o", ms=7, color=SERIES[0])
    ax1.text(A[0] + 0.06, A[1], "cone apex", color=INK, fontsize=10, ha="left", va="center")
    mid = (A + T) / 2
    rot = np.degrees(np.arctan2(*(A - T)[::-1])) - 180
    ax1.text(*(mid + 0.07 * np.array([np.sin(d), np.cos(d)])), "R = 1/tan δ", color=INK, fontsize=11,
             rotation=rot, rotation_mode="anchor", ha="center", va="center")
    ax1.text(0.5 * np.cos(d) - 0.04, 0.5 * np.sin(d) + 0.04, "1", color=INK2, fontsize=10, ha="right")
    ax1.text(-T[0] / 2, T[1] - 0.05, "declination circle (edge-on)", color=INK2, fontsize=9, ha="center",
             va="top")
    ax1.text(1.08, 0.03, "equator", color=INK2, fontsize=9, ha="right", va="bottom")
    ax1.text(-0.95, -0.28, wrap("(b) Side view: the cone tangent to the sphere along the field's declination", 40),
             color=INK2, fontsize=10, ha="left", va="top")
    ax1.set_xlim(*xlims[1])
    ax1.set_ylim(*ylims[1])

    # (c) developed cone = local sky around the field, North up and East left (as seen on the sky)
    A2 = np.array([0.0, R])
    T0 = np.zeros(2)  # catalog position
    T1 = np.array([-R * np.sin(phi), R - R * np.cos(phi)])  # apparent position, shifted East by s
    for p in (T0, T1):  # meridians: straight lines through the apex on the developed cone
        g = (p - A2) / np.linalg.norm(p - A2)
        ax2.plot(*np.c_[A2, p + 0.55 * g], color=AXIS, lw=1.2, ls="--", zorder=1)
    arc(ax2, A2, R, -np.pi / 2 - phi - 0.25, -np.pi / 2 + 0.25, color=INK2, lw=1, ls=":")
    ax2.text(0.3, 0.04, "declination\ncircle", color=INK2, fontsize=9, ha="left", va="bottom")
    ax2.plot(*A2, "o", ms=7, color=SERIES[0])
    ax2.text(A2[0] + 0.05, A2[1] + 0.02, "cone apex\n(toward the pole)", color=INK, fontsize=10, ha="left",
             va="bottom")

    # angle between the meridians at the apex = dPA
    arc(ax2, A2, 0.26, -np.pi / 2 - phi, -np.pi / 2, color=INK, lw=1.2)
    a_m = -np.pi / 2 - phi / 2
    ax2.text(*(A2 + 0.38 * np.array([np.cos(a_m), np.sin(a_m)])), "ΔPA", color=INK, fontsize=11, ha="center",
             va="center")

    # East shift along the declination circle (beta . e), exaggerated
    a_s = np.linspace(-np.pi / 2, -np.pi / 2 - phi, 40)
    ax2.plot(A2[0] + (R + 0.0) * np.cos(a_s), A2[1] + R * np.sin(a_s), color=SERIES[1], lw=2.4, zorder=3)
    arrow(ax2, A2 + R * np.array([np.cos(a_s[-3]), np.sin(a_s[-3])]), T1, SERIES[1], 2.4)
    ax2.text(T1[0] / 2, -0.2, "s = β · ê\n(East shift)", color=INK, fontsize=10, ha="center", va="top")

    # local North (toward the apex) and the detector +Y axis, which keeps its direction
    L = 0.42
    u = np.array([-np.sin(np.radians(pa)), np.cos(np.radians(pa))])  # PA East of North; East is left
    for p, lab, ha, pa_lab in ((T0, "catalog\nposition", "left", "PA"), (T1, "apparent\nposition", "right",
                                                                           "PA + ΔPA")):
        n = (A2 - p) / np.linalg.norm(A2 - p)
        arrow(ax2, p, p + L * n, PURPLE, 2.0)
        arrow(ax2, p, p + L * u, SERIES[2], 2.0)
        a_n, a_u = np.arctan2(n[1], n[0]), np.arctan2(u[1], u[0])
        arc(ax2, p, 0.2, a_n, a_u, color=INK, lw=1.1)
        a_m = (a_n + a_u) / 2
        ax2.text(*(p + (L + 0.1) * np.array([np.cos(a_m), np.sin(a_m)])), pa_lab, color=INK, fontsize=10,
                 ha="center", va="bottom")
        ax2.plot(*p, "*", ms=16, color=SERIES[1], mec=SURFACE, mew=1, zorder=5)
        ax2.text(p[0] + (0.07 if ha == "left" else -0.07), p[1] - 0.04, lab, color=INK, fontsize=9.5, ha=ha,
                 va="top")
    ax2.text(*(T0 + L * (A2 - T0) / R + [0.03, 0]), "N", color=INK, fontsize=10, ha="left", va="center")
    ax2.text(*(T0 + L * u + [0.03, 0]), "+Y", color=INK, fontsize=10, ha="left", va="center")
    for k, (col, lab) in enumerate(((PURPLE, "local North"), (SERIES[2], "detector +Y"))):
        y = R - 0.12 - 0.14 * k
        arrow(ax2, (-0.96, y), (-0.78, y), col, 2.0)
        ax2.text(-0.74, y, lab, color=INK, fontsize=9.5, ha="left", va="center")
    c = np.array([0.58, -0.62])  # sky compass
    arrow(ax2, c, c + [0, 0.25], INK2, 1.2)
    arrow(ax2, c, c + [-0.25, 0], INK2, 1.2)
    ax2.text(*(c + [0, 0.28]), "N", color=INK2, fontsize=10, ha="center", va="bottom")
    ax2.text(*(c + [-0.28, 0]), "E", color=INK2, fontsize=10, ha="right", va="center")

    # relation to the formula
    ax2.text(-0.9, R + 0.42, "ΔPA = s / R\n   = (β · ê) tan δ", color=INK,
             fontsize=11, ha="left", va="top", multialignment="left", linespacing=1.5,
             bbox=dict(facecolor=SURFACE, edgecolor=AXIS, boxstyle="round,pad=0.5"))
    ax2.text(-0.98, -0.78, wrap("(c) The local sky around the field, with a grossly exaggerated aberration shift. "
                                "The target moves East by s = β · ê (a) along the declination circle; the "
                                "detector +Y keeps its direction, but North turns by ΔPA, so the position angle "
                                "changes by ΔPA. A North-South shift moves along the meridian and does not turn "
                                "North. For δ < 0 the apex is toward the South pole and ΔPA changes sign.", 52),
             color=INK2, fontsize=9.5, ha="left", va="top")
    ax2.set_xlim(*xlims[2])
    ax2.set_ylim(*ylims[2])

    path = os.path.join(outdir, "velocity_aberration_pa_geometry.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--outdir", default=os.path.join(os.path.dirname(__file__), "..", "docs",
                                                           "attitude_model"),
                    help="Output directory (default: docs/attitude_model)")
    args = ap.parse_args()
    plot_velocity_aberration_diagram(args.outdir)
