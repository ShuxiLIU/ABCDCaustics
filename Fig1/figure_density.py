"""Conceptual Fig. 1: computed rays and a ray-density caustic section.

Run: python Fig1/figure_density.py
Two thin elements are present in the 4x4 transfer matrix, while their material
surfaces are omitted. A cubic input phase generates a three-cusp caustic.
All lengths are arbitrary display units; no manuscript case parameters occur.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "Fig1"
EYE = np.eye(2)
Z1, Z2, Z_VIEW, Z_END = 2.7, 5.1, 8.75, 8.75
G = 0.024
TILT = np.array([0.025, -0.015])
R_APERTURE = 1.82
SOURCE_SIGMA = 1.4
SCREEN_HALF_WIDTH = 4.0
RADIANCE_STOPS = [
    (0.00, "#071526"), (0.08, "#112f4c"), (0.24, "#1b5975"),
    (0.45, "#348aa0"), (0.67, "#62b9c2"),
    (0.84, "#afe0df"), (1.00, "#fff1d6"),
]
RADIANCE_CMAP = LinearSegmentedColormap.from_list("ray_radiance", RADIANCE_STOPS)


def rotated_power(degrees: float, eigenvalues: tuple[float, float]) -> np.ndarray:
    angle = math.radians(degrees)
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    return rotation @ np.diag(eigenvalues) @ rotation.T


K1 = rotated_power(0.0, (0.085, 0.035))
K2 = rotated_power(45.0, (0.045, 0.015))
J4 = np.block([[np.zeros((2, 2)), EYE], [-EYE, np.zeros((2, 2))]])


def free(d: float) -> np.ndarray:
    return np.block([[EYE, d * EYE], [np.zeros((2, 2)), EYE]])


def element(k: np.ndarray) -> np.ndarray:
    return np.block([[EYE, np.zeros((2, 2))], [-k, EYE]])


def transfer(z: float) -> np.ndarray:
    if z <= Z1:
        return free(z)
    first = element(K1) @ free(Z1)
    if z <= Z2:
        return free(z - Z1) @ first
    return free(z - Z2) @ element(K2) @ free(Z2 - Z1) @ first


def ab(z: float) -> tuple[np.ndarray, np.ndarray]:
    m = transfer(z)
    return m[:2, :2], m[:2, 2:]


def sample_source(n: int, rng: np.random.Generator) -> np.ndarray:
    """Equal-weight rays drawn from a truncated Gaussian input irradiance."""
    total = 1 - np.exp(-R_APERTURE**2/(2*SOURCE_SIGMA**2))
    rho = SOURCE_SIGMA * np.sqrt(-2*np.log1p(-rng.random(n)*total))
    phi = 2*math.pi*rng.random(n)
    return np.stack([rho*np.cos(phi), rho*np.sin(phi)])


def optical_path(r0: np.ndarray) -> np.ndarray:
    x, y = r0
    return G/3 * (x**3 - 3*x*y**2) + TILT[0]*x + TILT[1]*y


def initial_slope(r0: np.ndarray) -> np.ndarray:
    x, y = r0
    tilt = TILT.reshape((2,) + (1,)*(r0.ndim-1))
    return tilt + G * np.stack([x*x-y*y, -2*x*y])


def map_many(z: float, r0: np.ndarray) -> np.ndarray:
    a, b = ab(z)
    return a @ r0 + b @ initial_slope(r0)


def critical_curve(z: float, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # det(A + B H_W)=0 is the caustic condition for optical path W=Phi/k.
    # Along each input azimuth the determinant is quadratic in source radius.
    a, b = ab(z)
    rho = np.empty_like(angles)
    det_a = np.linalg.det(a)
    for j, angle in enumerate(angles):
        h = 2*G*np.array([[math.cos(angle), -math.sin(angle)],
                          [-math.sin(angle), -math.cos(angle)]])
        det_plus = np.linalg.det(a + b @ h)
        det_minus = np.linalg.det(a - b @ h)
        coeff2 = (det_plus + det_minus)/2 - det_a
        coeff1 = (det_plus - det_minus)/2
        roots = np.roots([coeff2, coeff1, det_a])
        positive = roots[np.isreal(roots) & (roots.real > 0)].real
        if len(positive) != 1:
            raise ValueError(f"Expected one positive critical radius at angle {angle}")
        rho[j] = positive[0]
    e = np.stack([np.cos(angles), np.sin(angles)])
    return map_many(z, rho*e), rho


def jacobian_determinants(z: float, angles: np.ndarray, rho: np.ndarray) -> np.ndarray:
    a, b = ab(z)
    e = np.stack([np.cos(angles), np.sin(angles)])
    determinants = []
    for j in range(len(angles)):
        x, y = rho[j]*e[:, j]
        h = 2*G*np.array([[x, -y], [-y, -x]])
        determinants.append(np.linalg.det(a + b @ h))
    return np.asarray(determinants)


def project(xy: np.ndarray, z: float) -> np.ndarray:
    """An explicit, fixed oblique view, so every ray and contour shares it."""
    x, y = xy
    return np.stack([z + 0.27*x,
                     0.045*z + 0.18*x + 0.47*y])


def density_image() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261112)
    n = 1_200_000
    r0 = sample_source(n, rng)
    hits = map_many(Z_VIEW, r0)
    lim = 1.95
    hist, _, _ = np.histogram2d(hits[0], hits[1], bins=560,
                                range=[[-lim, lim], [-lim, lim]])
    smooth = gaussian_filter(hist, 1.2)
    # Log response displays both the caustic and its surrounding ray field.
    value = np.log1p(smooth)
    cap = np.quantile(value[value > 0], 0.9995)
    normalized = np.clip(value / cap, 0, 1) ** 1.2
    rgb = RADIANCE_CMAP(normalized)[..., :3]
    return rgb.transpose(1, 0, 2), hits


def volumetric_emission() -> np.ndarray:
    """Project local 3D ray crowding into a luminous side view.

    Every voxel is populated only by traced rays. A nonlinear display response
    makes the high-density caustic glow without drawing an analytic surface.
    """
    rng = np.random.default_rng(211)
    count = 160_000
    r0 = sample_source(count, rng)
    zs = np.linspace(0, Z_END, 150)
    xlo, xhi, ylo, yhi = -1.4, 11.1, -2.8, 2.8
    width, height = 1400, 630
    field = np.zeros((height, width), dtype=np.float32)
    lim, bins = 4.6, 180
    coords = np.linspace(-lim + lim/bins, lim - lim/bins, bins)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    for z in zs:
        xy = map_many(float(z), r0)
        local, _, _ = np.histogram2d(xy[0], xy[1], bins=bins,
                                     range=[[-lim, lim], [-lim, lim]])
        local = gaussian_filter(local, 0.85)
        uv = project(np.stack([gx, gy]), float(z))
        ix = np.floor((uv[0] - xlo)/(xhi - xlo)*width).astype(np.int32)
        iy = np.floor((uv[1] - ylo)/(yhi - ylo)*height).astype(np.int32)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        index = iy[inside]*width + ix[inside]
        field += np.bincount(index, weights=local[inside]**1.55,
                             minlength=height*width).reshape(height, width)
    core = gaussian_filter(field, (2.6, 7.0))
    cap = np.quantile(core[core > 0], 0.9995)
    intensity = np.clip(core/cap, 0, 1)**0.82
    bloom = 0.32*gaussian_filter(intensity, 9) + 0.20*gaussian_filter(intensity, 24)
    intensity = np.clip(intensity + bloom, 0, 1)
    return RADIANCE_CMAP(intensity)[..., :3]


def interactive_viewer(hits: np.ndarray) -> None:
    """Standalone 3D companion inspired by the reference's ray/screen view."""
    fig = go.Figure()

    def add_frame(z: float, half_width: float, color: str) -> None:
        a = half_width
        fig.add_trace(go.Scatter3d(
            x=[z, z, z, z, z],
            y=[-a, a, a, -a, -a],
            z=[-a, -a, a, a, -a],
            mode="lines", line=dict(color=color, width=3.5),
            opacity=1.0, showlegend=False, hoverinfo="skip"))

    rng = np.random.default_rng(31)
    n = 1500
    r0 = sample_source(n, rng)
    zs = [0, Z1, Z2, Z_END]
    positions = [map_many(z, r0) for z in zs]
    rz, rx, ry = [], [], []
    for j in range(n):
        for z, p in zip(zs, positions):
            rz.append(z)
            rx.append(p[0, j])
            ry.append(p[1, j])
        rz.append(None); rx.append(None); ry.append(None)
    fig.add_trace(go.Scatter3d(x=rz, y=rx, z=ry, mode="lines",
                               line=dict(color="#70d8ff", width=1.1),
                               opacity=0.16, showlegend=False, hoverinfo="skip"))

    grid = np.linspace(-4.3, 4.3, 65)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    phase = np.cos(2*math.pi*optical_path(np.stack([gx, gy]))/0.32)
    fig.add_trace(go.Surface(x=np.zeros_like(gx), y=gx, z=gy,
                             surfacecolor=phase, cmin=-1, cmax=1,
                             colorscale=[[0, "#17475e"], [0.5, "#4b9fb0"],
                                         [1, "#b7e4e3"]],
                             opacity=0.57, showscale=False,
                             showlegend=False, hoverinfo="skip"))
    add_frame(0.0, 4.3, "#9fe4ee")

    lim, bins = SCREEN_HALF_WIDTH, 240
    hist, _, _ = np.histogram2d(hits[0], hits[1], bins=bins,
                                range=[[-lim,lim],[-lim,lim]])
    h = np.log1p(gaussian_filter(hist, 0.65))
    h /= np.quantile(h[h > 0], 0.999)
    coords = np.linspace(-lim, lim, bins)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    fig.add_trace(go.Surface(x=np.full_like(xx, Z_VIEW), y=xx, z=yy,
                             surfacecolor=np.clip(h,0,1),
                             cmin=0, cmax=1, colorscale=RADIANCE_STOPS,
                             opacity=0.34, showscale=False,
                             showlegend=False, hoverinfo="skip"))
    add_frame(Z_VIEW, SCREEN_HALF_WIDTH, "#d7f4e9")

    for z in (Z1, Z2):
        a = 4.1
        fig.add_trace(go.Scatter3d(
            x=[z]*5, y=[-a,a,a,-a,-a], z=[-a,-a,a,a,-a],
            mode="lines", line=dict(color="#879fb3", width=2, dash="dot"),
            opacity=0.45, showlegend=False, hoverinfo="skip"))
    fig.update_layout(
        paper_bgcolor="#071526",
        margin=dict(l=0,r=0,t=0,b=0),
        showlegend=False,
        scene=dict(
            bgcolor="#071526",
            xaxis=dict(range=[-0.5,10.2], visible=False),
            yaxis=dict(range=[-4.5,4.5], visible=False),
            zaxis=dict(range=[-4.5,4.5], visible=False),
            aspectmode="manual", aspectratio=dict(x=1.6,y=0.8,z=0.8),
            camera=dict(eye=dict(x=1.15,y=-1.30,z=0.78),
                        center=dict(x=0,y=0,z=0))),
    )
    fig.write_html(ROOT / "Fig1_concept_viewer.html",
                   include_plotlyjs=True, full_html=True,
                   config={"displaylogo": False, "responsive": True})


def build() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    assert np.linalg.norm(transfer(Z_VIEW).T @ J4 @ transfer(Z_VIEW)-J4) < 1e-12
    probe = np.array([[0.37, -0.82, 1.15], [0.61, 0.24, -0.53]])
    eps = 1e-6
    fd_grad = np.empty_like(probe)
    fd_map = np.empty((2, 2, probe.shape[1]))
    for axis in range(2):
        delta = np.zeros_like(probe)
        delta[axis] = eps
        fd_grad[axis] = (optical_path(probe + delta) -
                         optical_path(probe - delta))/(2*eps)
        fd_map[:, axis, :] = (map_many(Z_VIEW, probe + delta) -
                              map_many(Z_VIEW, probe - delta))/(2*eps)
    assert np.max(np.abs(fd_grad-initial_slope(probe))) < 1e-8
    a, b = ab(Z_VIEW)
    for i, (x, y) in enumerate(probe.T):
        h = 2*G*np.array([[x, -y], [-y, -x]])
        assert np.linalg.norm(fd_map[:, :, i]-(a+b@h)) < 1e-8
    angles = np.linspace(0, 2*math.pi, 721)
    section, rho = critical_curve(Z_VIEW, angles)
    assert rho.min() > 0
    max_det = np.max(np.abs(jacobian_determinants(Z_VIEW, angles, rho)))
    assert max_det < 1e-12
    density, hits = density_image()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    background = "#071526"
    fig = plt.figure(figsize=(12.6, 5.0), dpi=220, facecolor=background)
    main = fig.add_axes([0.025, 0.03, 0.62, 0.94], facecolor=background)
    inset = fig.add_axes([0.69, 0.10, 0.275, 0.80], facecolor=background)
    main.set_xlim(-1.9, 10.8)
    main.set_ylim(-2.9, 3.1)
    main.axis("off")

    main.imshow(volumetric_emission(), extent=[-1.4, 11.1, -2.8, 2.8],
                origin="lower", interpolation="bilinear", zorder=0)

    # Phase plane: cubic optical-path contours that generate the ray slopes.
    grid = np.linspace(-4.3, 4.3, 84)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    phase = np.cos(2*math.pi*optical_path(np.stack([gx, gy]))/0.32)
    p = project(np.stack([gx, gy]), 0)
    phase_cmap = LinearSegmentedColormap.from_list(
        "phase", ["#102b43", "#19516a", "#348a9e", "#b2e2df"])
    main.pcolormesh(p[0], p[1], phase, shading="gouraud",
                    cmap=phase_cmap, vmin=-1, vmax=1, alpha=0.76,
                    rasterized=True, zorder=2)
    corners = np.array([[-4.3,-4.3], [4.3,-4.3], [4.3,4.3], [-4.3,4.3]]).T
    outline = project(corners, 0).T
    main.add_patch(Polygon(outline, closed=True, fill=False,
                           edgecolor="#68cce2", lw=1.8, alpha=0.82, zorder=3))

    # The optical train has no rendered surfaces; its interval is explicit.
    main.axvspan(Z1-0.25, Z2+0.25, color="#5e9bc4", alpha=0.055, zorder=1)
    for z in (Z1, Z2):
        main.plot([z, z], [-2.52, 2.58], color="#76a9cc",
                  lw=0.7, ls=(0, (2, 5)), alpha=0.28, zorder=2)

    # Every displayed ray has identical brightness; crowding makes the glow.
    r0 = sample_source(7000, np.random.default_rng(57))
    planes = [0.0, Z1, Z2, Z_END]
    projected = [project(map_many(z, r0), z).T for z in planes]
    segments = np.concatenate([
        np.stack([projected[j], projected[j+1]], axis=1)
        for j in range(len(planes)-1)
    ])
    cloud = LineCollection(segments, linewidths=0.26,
                           colors=(0.36, 0.83, 1.0, 0.027),
                           rasterized=True, zorder=4)
    main.add_collection(cloud)

    # Mark the transverse sampling plane, then resolve it on the right.
    screen_corners = np.array([[-SCREEN_HALF_WIDTH,-SCREEN_HALF_WIDTH],
                               [SCREEN_HALF_WIDTH,-SCREEN_HALF_WIDTH],
                               [SCREEN_HALF_WIDTH,SCREEN_HALF_WIDTH],
                               [-SCREEN_HALF_WIDTH,SCREEN_HALF_WIDTH]]).T
    screen = project(screen_corners, Z_VIEW).T
    main.add_patch(Polygon(screen, closed=True, facecolor="none",
                           edgecolor="#91b5d0", lw=1.8,
                           alpha=0.62, zorder=6))

    inset.imshow(density, extent=[-1.95, 1.95, -1.95, 1.95],
                 origin="lower", interpolation="bilinear", zorder=1)
    inset.set_xlim(-1.95, 1.95)
    inset.set_ylim(-1.95, 1.95)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_color("#667b91")
        spine.set_linewidth(0.8)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(ROOT / f"Fig1_concept.{ext}", dpi=220,
                    facecolor=background, bbox_inches=None,
                    metadata={"Title": "Generalized ray mapping and caustic"}
                    if ext == "pdf" else None)
    plt.close(fig)
    interactive_viewer(hits)
    print("caustic determinant residual", max_det)
    print("output", ROOT / "Fig1_concept.png")


if __name__ == "__main__":
    build()
