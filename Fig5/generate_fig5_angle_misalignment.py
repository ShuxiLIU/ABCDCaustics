"""Simulate azimuthal lens mismatch for the straight inverse-designed field.

Compute five transverse intensity planes and core metrics at 1 cm spacing.
Generate the straight Fig. 4 phase dataset before running this script.
Use --diagnostics-only for selected core regions or --plots-only to reuse a run.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import fft
from main_lobe_metrics import (MainLobeAnalyzer, diagnostic_cases, method_metadata,
                               THRESHOLD, RANDOM_SEED)


ROOT = Path(__file__).resolve().parents[1]
FIG4 = ROOT / "outputs" / "Fig4"
OUT = ROOT / "outputs" / "Fig5" / "angle_misalignment"
SOURCE = FIG4 / "Fig4_straight_focus_Burch_HardCut_L24um_theta90deg_1200x1200_phase_data.npz"
ANGLES_DEG = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
IMAGE_Z_CM = (10, 20, 30, 40, 50)
METRIC_Z_CM = tuple(range(10, 51, 1))
PLOT_HALF_WIDTH_MM = 2.0
PAD_FACTOR = 4
ANGLE_COLORS = ("#3B6FB6", "#E68632", "#2F8F5B", "#C94C4C",
                "#8A63B8", "#7A5A45", "#D765AD", "#777777")
LINE_STYLES = ("-", "--", "-.", ":", (0, (7, 2)), (0, (5, 2, 1, 2)),
               (0, (2, 1)), (0, (8, 2, 2, 2, 2, 2)))


def rotated_cylinder(axis: np.ndarray, angle_rad: float,
                     wavelength_m: float, focal_length_m: float) -> np.ndarray:
    # A rotated cylinder focuses along u=x*cos(delta)+y*sin(delta).
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    u = axis[None, :] * c + axis[:, None] * s
    return np.exp(-1j * np.pi * u**2 / (wavelength_m * focal_length_m)).astype(np.complex64)


class MorphologyMetrics:
    """Full-field intensity-weighted central moments, without thresholds.

    Every pixel in the padded propagation grid contributes. The finite
    computational window is recorded explicitly and can be checked with
    --check-window. The +/-2 mm display crop is not an integration aperture.
    """

    def __init__(self, axis_m: np.ndarray):
        self.axis_mm = axis_m * 1e3
        self.display_mask = ((np.abs(self.axis_mm[:, None]) <= PLOT_HALF_WIDTH_MM)
                             & (np.abs(self.axis_mm[None, :]) <= PLOT_HALF_WIDTH_MM))

    def measure(self, intensity: np.ndarray) -> dict[str, float]:
        marginal_x = intensity.sum(axis=0, dtype=np.float64)
        marginal_y = intensity.sum(axis=1, dtype=np.float64)
        total = float(marginal_x.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Intensity must have finite positive total power.")
        mean_x = float(marginal_x @ self.axis_mm / total)
        mean_y = float(marginal_y @ self.axis_mm / total)
        centered_x = self.axis_mm - mean_x
        centered_y = self.axis_mm - mean_y
        var_x = float(marginal_x @ centered_x**2 / total)
        var_y = float(marginal_y @ centered_y**2 / total)
        cross = float(np.sum(intensity * centered_y[:, None] * centered_x[None, :],
                             dtype=np.float64) / total)
        qxy = 2 * cross / (var_x + var_y)
        anisotropy = float(np.hypot(var_x - var_y, 2 * cross) / (var_x + var_y))
        boundary_power = float(intensity[:16].sum(dtype=np.float64)
                               + intensity[-16:].sum(dtype=np.float64)
                               + intensity[16:-16, :16].sum(dtype=np.float64)
                               + intensity[16:-16, -16:].sum(dtype=np.float64))
        return {
            "r_rms_mm": float(np.sqrt(var_x + var_y)),
            "qxy": float(qxy),
            "centroid_x_mm": mean_x,
            "centroid_y_mm": mean_y,
            "sigma_x_squared_mm2": var_x,
            "sigma_y_squared_mm2": var_y,
            "sigma_xy_mm2": cross,
            "second_moment_anisotropy": anisotropy,
            "power_in_display_square_fraction": float(intensity[self.display_mask].sum(dtype=np.float64) / total),
            "full_window_power": total,
            "outer_16_pixel_border_power_fraction": boundary_power / total,
        }

def simulate(padding_factor: int = PAD_FACTOR,
             angles_deg=ANGLES_DEG, z_values_cm=METRIC_Z_CM,
             capture_images: bool = True,
             main_lobe_threshold: float = THRESHOLD,
             diagnostics_only: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    data = np.load(SOURCE, allow_pickle=False)
    axis_m = data["x"].astype(np.float64)
    pitch = float(data["pixel_pitch_m"])
    wavelength = float(data["wavelength_m"])
    amplitude = data["theory_amplitude"].astype(np.float32)
    phase = data["phase_rad"].astype(np.float32)
    data.close()
    field = (amplitude * np.exp(1j * phase)).astype(np.complex64)

    n = field.shape[0]
    n_pad = n * padding_factor
    start = (n_pad - n) // 2
    padded = np.zeros((n_pad, n_pad), dtype=np.complex64)
    padded[start:start + n, start:start + n] = field
    frequency = np.fft.fftfreq(n_pad, d=pitch)
    axis_pad = (np.arange(n_pad) - (n_pad - 1) / 2) * pitch
    crop = np.s_[start:start + n, start:start + n]
    metrics = MorphologyMetrics(axis_pad)
    main_lobe = MainLobeAnalyzer(axis_m, main_lobe_threshold)
    selected_diagnostics = (set(diagnostic_cases(angles_deg,z_values_cm))
                            if capture_images or diagnostics_only else set())
    diagnostic_records = []
    diagnostic_dir = OUT / "main_lobe_diagnostics"
    if capture_images or diagnostics_only:
        diagnostic_dir.mkdir(parents=True,exist_ok=True)

    # Propagate to the lens, then reuse each angle's Fourier spectrum at every z.
    h_to_lens_1d = np.exp(-1j * np.pi * wavelength * 0.050 * frequency**2).astype(np.complex64)
    spectrum_at_input = fft.fft2(padded, workers=4)
    at_lens = fft.ifft2(spectrum_at_input * h_to_lens_1d[:, None] * h_to_lens_1d[None, :],
                        workers=4).astype(np.complex64)

    image_z_cm = IMAGE_Z_CM if capture_images else ()
    stack = np.empty((len(angles_deg), len(image_z_cm), n, n), dtype=np.float32)
    image_index = {z_cm: i for i, z_cm in enumerate(image_z_cm)}
    rows = []
    for ai, angle_deg in enumerate(angles_deg):
        before_count=len(rows)
        optic = rotated_cylinder(axis_pad, np.deg2rad(angle_deg), wavelength, 0.100)
        spectrum = fft.fft2((at_lens * optic).astype(np.complex64), workers=4)
        for z_cm in z_values_cm:
            if diagnostics_only and (float(angle_deg),int(z_cm)) not in selected_diagnostics:
                continue
            z_after_lens = z_cm / 100.0 - 0.050
            # Separable Fresnel transfer: reuse each angle's spectrum and avoid
            # forming a full double-precision phase array at every distance.
            transfer_1d = np.exp(-1j * np.pi * wavelength * z_after_lens
                                 * frequency**2).astype(np.complex64)
            propagated_spectrum = spectrum * transfer_1d[:, None]
            propagated_spectrum *= transfer_1d[None, :]
            output = fft.ifft2(propagated_spectrum, workers=4)
            intensity_full = np.abs(output)**2
            intensity = intensity_full[crop]
            if z_cm in image_index:
                stack[ai, image_index[z_cm]] = intensity.astype(np.float32)
            chosen = (float(angle_deg),int(z_cm)) in selected_diagnostics
            core_result = main_lobe.analyze(intensity,keep_details=chosen)
            if chosen:
                filename = f"core_delta{angle_deg:g}_z{z_cm}cm.png"
                diagnostic_path = diagnostic_dir / filename
                main_lobe.save_diagnostic(intensity,core_result,diagnostic_path,angle_deg,z_cm)
                sensitivities = []
                for threshold in (0.4,0.5,0.6):
                    comparison = MainLobeAnalyzer(axis_m,threshold).analyze(intensity)
                    sensitivities.append({"threshold":threshold,
                                          "radius_mm":comparison["main_lobe_radius_mm"],
                                          "noncircularity":comparison["main_lobe_noncircularity"]})
                diagnostic_records.append({"angle_deg":angle_deg,"z_cm":z_cm,
                                           "file":str(diagnostic_path.relative_to(ROOT)),
                                           "threshold_sensitivity":sensitivities})
                core_result.pop("details")
            rows.append({"angle_deg": angle_deg, "z_after_input_cm": z_cm,
                         **metrics.measure(intensity_full),**core_result})
        print(f"padding={padding_factor}, angle={angle_deg:g} deg: "
              f"{len(rows)-before_count} propagation planes computed", flush=True)

    metadata = {
        "source_npz": str(SOURCE.relative_to(ROOT)),
        "grid_shape": list(field.shape),
        "pixel_pitch_m": pitch,
        "wavelength_m": wavelength,
        "cylindrical_lens_focal_length_m": 0.100,
        "input_to_lens_m": 0.050,
        "padding_factor": padding_factor,
        "metric_full_grid_shape": [n_pad, n_pad],
        "metric_window_width_mm": n_pad * pitch * 1e3,
        "angle_model": "exp[-i*pi*(x*cos(delta)+y*sin(delta))^2/(lambda*f)]",
        "angles_deg": list(angles_deg),
        "image_z_after_input_cm": list(image_z_cm),
        "metric_z_after_input_cm": list(z_values_cm),
        "panel_b_intensity_mapping": "Linear intensity, each plane normalized independently to its own maximum.",
        "panel_b_display_extent_mm": [-PLOT_HALF_WIDTH_MM, PLOT_HALF_WIDTH_MM],
        "panel_b_tick_positions_mm": [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
        "panel_c_features": {
            "upper": "main_lobe_radius_mm",
            "lower": "main_lobe_noncircularity",
            "main_lobe_method":method_metadata(main_lobe_threshold),
            "upper_inset":"Enlarges the four curves for delta <= 0.5 degrees.",
            "whole_beam_diagnostics":"Full-field r_rms_mm and qxy remain in the rows for comparison, but are not plotted as main-lobe metrics.",
        },
        "diagnostic_random_seed":RANDOM_SEED,
        "main_lobe_diagnostics":diagnostic_records,
        "legend_mapping": [{"angle_deg": a, "color": c, "linestyle": str(s)}
                           for a, c, s in zip(ANGLES_DEG, ANGLE_COLORS, LINE_STYLES)],
        "metrics": rows,
    }
    return stack, axis_m, metadata


def draw_panel_b(path: Path, stack: np.ndarray, axis_m: np.ndarray) -> None:
    axis_mm = axis_m * 1e3
    extent = [axis_mm[0], axis_mm[-1], axis_mm[0], axis_mm[-1]]
    width_in, gap_in, margin_in, footer_in = 10.0, 0.008, 0.04, 0.55
    size_in = (width_in - 2 * margin_in - 4 * gap_in) / len(IMAGE_Z_CM)
    grid_height_in = len(ANGLES_DEG) * size_in + (len(ANGLES_DEG) - 1) * gap_in
    height_in = grid_height_in + footer_in + margin_in
    fig = plt.figure(figsize=(width_in, height_in))
    ticks_mm = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    for ai in range(len(ANGLES_DEG)):
        for zi in range(len(IMAGE_Z_CM)):
            ax = fig.add_axes([
                (margin_in + zi * (size_in + gap_in)) / width_in,
                (footer_in + (len(ANGLES_DEG) - 1 - ai) * (size_in + gap_in)) / height_in,
                size_in / width_in, size_in / height_in,
            ])
            image = stack[ai, zi]
            normalized = image / max(float(image.max()), 1e-30)
            im = ax.imshow(normalized, origin="lower", extent=extent, cmap="inferno",
                           vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xlim(-PLOT_HALF_WIDTH_MM, PLOT_HALF_WIDTH_MM)
            ax.set_ylim(-PLOT_HALF_WIDTH_MM, PLOT_HALF_WIDTH_MM)
            ax.set_aspect("equal")
            ax.set_xticks(ticks_mm)
            ax.set_yticks(ticks_mm)
            ax.tick_params(axis="both", which="major", direction="in", length=2.4,
                           width=0.55, colors="white", labelbottom=False,
                           labelleft=False, labeltop=False, labelright=False,
                           top=True, right=True, bottom=True, left=True, pad=0)
            for spine in ax.spines.values():
                spine.set_color("white")
                spine.set_linewidth(0.45)
    colorbar_width = 0.76 * 0.70
    colorbar_center_x = 0.40
    cax = fig.add_axes([colorbar_center_x - colorbar_width / 2,
                        0.18 / height_in, colorbar_width, 0.14 / height_in])
    colorbar = fig.colorbar(im, cax=cax, orientation="horizontal",
                            ticks=[0, 0.25, 0.5, 0.75, 1.0])
    colorbar.ax.tick_params(axis="x", direction="in", length=4.0, width=0.8,
                            top=True, bottom=True, labelbottom=False, labeltop=False)
    colorbar.outline.set_linewidth(0.6)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def draw_panel_c(path: Path, metadata: dict) -> None:
    rows = metadata["metrics"]
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 23,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.8), sharex=True)
    for i, angle in enumerate(ANGLES_DEG):
        these = [row for row in rows if row["angle_deg"] == angle]
        z_cm = [row["z_after_input_cm"] for row in these]
        color = ANGLE_COLORS[i]
        style = LINE_STYLES[i]
        axes[0].plot(z_cm, [row["main_lobe_radius_mm"] for row in these],
                     color=color, linestyle=style, linewidth=2.0, label=f"{angle:g}°")
        axes[1].plot(z_cm, [row["main_lobe_noncircularity"] for row in these],
                     color=color, linestyle=style, linewidth=2.0)
    axes[1].set_ylim(0,1)
    axes[1].set_yticks([0,.25,.5,.75,1])
    inset=axes[0].inset_axes([.10,.51,.36,.44])
    for i,angle in enumerate(ANGLES_DEG[:4]):
        these=[row for row in rows if row["angle_deg"]==angle]
        inset.plot([r["z_after_input_cm"] for r in these],
                   [r["main_lobe_radius_mm"] for r in these],
                   color=ANGLE_COLORS[i],linestyle=LINE_STYLES[i],lw=1.5)
    inset.set_xlim(10,50)
    inset.set_ylim(0,.13)
    inset.set_xticks([10,30,50]);inset.set_yticks([0,.06,.12])
    inset.tick_params(direction="in",labelsize=20,length=4,pad=10)
    for ax in axes:
        ax.set_xlim(10, 50)
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.tick_params(axis="both", which="major", direction="in", length=8,
                       width=1.4, labelsize=23, pad=10)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily("Times New Roman")
            label.set_fontsize(23)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
    handles, labels = axes[0].get_legend_handles_labels()
    # Matplotlib fills legend columns first; reorder to keep the displayed rows
    # in ascending angle order.
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=4,
               fontsize=20, frameon=False, handlelength=2.9,
               columnspacing=1.3, handletextpad=0.5)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.08, top=0.855, hspace=0.13)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def draw_alignment_zoom(path, stack, axis_m, metadata):
    """Optional inset for the space beside panel (a): equal-scale focal cores."""
    plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42})
    fig,axes=plt.subplots(2,1,figsize=(3.4,6.8))
    axis_mm=axis_m*1000
    half_pixel=float(axis_mm[1]-axis_mm[0])/2
    extent=[axis_mm[0]-half_pixel,axis_mm[-1]+half_pixel,
            axis_mm[0]-half_pixel,axis_mm[-1]+half_pixel]
    zi=IMAGE_Z_CM.index(50)
    for ax,angle in zip(axes,(0.,.5)):
        ai=ANGLES_DEG.index(angle)
        I=stack[ai,zi]
        row=next(r for r in metadata["metrics"]
                 if r["angle_deg"]==angle and r["z_after_input_cm"]==50)
        peak=row["main_lobe_peak_interpolated"]
        ax.imshow(I/peak,origin="lower",extent=extent,cmap="inferno",
                  vmin=0,vmax=1,interpolation="bicubic")
        ax.contour(axis_mm,axis_mm,I,levels=[.5*peak],colors=["#56DDEB"],linewidths=.7)
        ax.set(xlim=(-.2,.2),ylim=(-.2,.2),xticks=[],yticks=[])
        ax.set_aspect("equal")
        ax.text(.05,.91,f"{angle:g}°",transform=ax.transAxes,
                fontsize=19,color="white",ha="left",va="top")
        ax.plot([.065,.165],[-.165,-.165],color="white",lw=2)
        ax.text(.115,-.15,"100 μm",ha="center",va="bottom",fontsize=12,color="white")
        for spine in ax.spines.values():
            spine.set_linewidth(.6)
    fig.suptitle("z = 50 cm",fontsize=20,y=.994)
    fig.subplots_adjust(left=.025,right=.975,bottom=.012,top=.946,hspace=.07)
    fig.savefig(path,dpi=300,bbox_inches="tight",pad_inches=.03)
    fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def make_preview() -> None:
    """Combine the computed intensity and metric panels in a contact sheet."""
    paths = (OUT / "Fig5b_focal_spot_sequence.png", OUT / "Fig5c_morphology_metrics.png")
    images = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        width = round(image.width * 1400 / image.height)
        images.append(image.resize((width, 1400), Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (sum(im.width for im in images) + 20, 1400), "white")
    canvas.paste(images[0], (0, 0))
    canvas.paste(images[1], (images[0].width + 20, 0))
    canvas.save(OUT / "Fig5_numerical_preview.png")


def make_diagnostics_preview(metadata):
    records=metadata.get("main_lobe_diagnostics",[])
    if not records:
        return
    tiles=[]
    for record in records:
        image=Image.open(ROOT/record["file"]).convert("RGB")
        tiles.append(image.resize((1100,round(image.height*1100/image.width)),
                                  Image.Resampling.LANCZOS))
    h=max(tile.height for tile in tiles)
    sheet=Image.new("RGB",(2200,((len(tiles)+1)//2)*h),"white")
    for i,tile in enumerate(tiles):
        sheet.paste(tile,((i%2)*1100,(i//2)*h))
    sheet.save(OUT/"main_lobe_diagnostics_preview.png")


def check_window_convergence() -> None:
    """Compare whole-field moments on enlarged grids at fixed pixel pitch.

    This checks finite propagation-window effects for representative on-axis
    and strongly distorted cases. It does not test the 8 um spatial sampling
    or imply an infinite-window limit for an ideal hard-edged input field.
    """
    results = []
    for padding in (2, 3, 4, 6):
        _, _, data = simulate(padding, angles_deg=(0.0, 2.0, 10.0),
                              z_values_cm=(10, 30, 50), capture_images=False)
        results.append({"padding_factor": padding,
                        "window_width_mm": data["metric_window_width_mm"],
                        "metrics": data["metrics"]})
    reference = {(r["angle_deg"], r["z_after_input_cm"]): r
                 for r in results[-1]["metrics"]}
    for run in results:
        for r in run["metrics"]:
            ref = reference[(r["angle_deg"], r["z_after_input_cm"])]
            r["r_rms_relative_difference_to_largest_window"] = r["r_rms_mm"] / ref["r_rms_mm"] - 1
            r["qxy_difference_to_largest_window"] = r["qxy"] - ref["qxy"]
        run["max_abs_rms_relative_difference_to_largest_window"] = max(
            abs(r["r_rms_relative_difference_to_largest_window"]) for r in run["metrics"])
        run["max_abs_qxy_difference_to_largest_window"] = max(
            abs(r["qxy_difference_to_largest_window"]) for r in run["metrics"])
        print(f"Window {run['window_width_mm']:g} mm: "
              f"max RMS relative change={run['max_abs_rms_relative_difference_to_largest_window']:.4%}, "
              f"max |Qxy change|={run['max_abs_qxy_difference_to_largest_window']:.6f}", flush=True)
    output = {"pixel_pitch_um": 8.0,
              "scope": "Representative finite-window checks, not an infinite-domain or spatial-resolution convergence proof.",
              "runs": results}
    (OUT / "moment_window_check.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true",
                        help="Reuse saved image intensities and 1 cm metrics without propagating again.")
    parser.add_argument("--padding-factor", type=int, choices=(2, 3, 4, 6), default=PAD_FACTOR,
                        help="Zero-padding factor; pixel pitch remains 8 um.")
    parser.add_argument("--check-window", action="store_true",
                        help="Compare representative full-field moments on 19.2 to 57.6 mm windows.")
    parser.add_argument("--main-lobe-threshold", type=float, default=THRESHOLD,
                        help="One fixed peak fraction for the bright focal-core definition.")
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="First inspect eight stratified random core selections, without recomputing curves.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.check_window:
        check_window_convergence()
        return
    if args.diagnostics_only:
        _,_,metadata=simulate(args.padding_factor,capture_images=False,
                              main_lobe_threshold=args.main_lobe_threshold,
                              diagnostics_only=True)
        (OUT/"main_lobe_diagnostics.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        make_diagnostics_preview(metadata)
        print(f"Core selection diagnostics saved under {OUT}")
        return
    print(f"Source field: {SOURCE}")
    if args.plots_only:
        cache = np.load(OUT / "intensity_planes.npz")
        stack, axis_m = cache["intensity"], cache["axis_m"]
        metadata = json.loads((OUT / "simulation_metrics.json").read_text(encoding="utf-8"))
    else:
        stack, axis_m, metadata = simulate(args.padding_factor,
                                           main_lobe_threshold=args.main_lobe_threshold)
        (OUT / "simulation_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        np.savez_compressed(OUT / "intensity_planes.npz", intensity=stack, axis_m=axis_m,
                            angles_deg=ANGLES_DEG, z_cm=IMAGE_Z_CM)
    draw_panel_b(OUT / "Fig5b_focal_spot_sequence.png", stack, axis_m)
    draw_panel_c(OUT / "Fig5c_morphology_metrics.png", metadata)
    draw_alignment_zoom(OUT/"Fig5a_optional_focal_core_comparison.png",stack,axis_m,metadata)
    make_preview()
    make_diagnostics_preview(metadata)
    print(f"Saved panels and 1 cm metrics under {OUT}")


if __name__ == "__main__":
    main()
