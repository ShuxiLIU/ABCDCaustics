"""Generate 20 hard-aperture Burch CGHs for the Fig. 4 beam pair."""

from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parents[1] / "outputs" / "Fig4"
OUTPUT_DIR = HERE / "CGH_20_BMP"
SOURCE_FILES = {
    "self_accelerating": HERE / "Fig4_inverse_Burch_HardCut_L32um_1200x1200_phase_data.npz",
    "straight_reference": HERE / "Fig4_straight_focus_Burch_HardCut_L32um_1200x1200_phase_data.npz",
}
PERIODS_UM = (32, 24)
ANGLES_DEG = (0, 30, 45, 60, 90)
PIXEL_PITCH_M = 8e-6
ROTATION_SUFFIX = "rot90CCW"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for name, path in SOURCE_FILES.items():
        with np.load(path, allow_pickle=False) as source:
            loaded[name] = {key: source[key] for key in
                            ("x", "y", "phase_rad", "theory_amplitude")}
    x = np.asarray(loaded["self_accelerating"]["x"], dtype=np.float64)
    y = np.asarray(loaded["self_accelerating"]["y"], dtype=np.float64)
    X, Y = np.meshgrid(x, y, indexing="xy")

    # Regenerate the expected files; retain unrelated existing outputs.
    names = {
        f"{beam}_T{period}um_theta{angle}deg_{ROTATION_SUFFIX}.bmp"
        for beam in SOURCE_FILES
        for period in PERIODS_UM
        for angle in ANGLES_DEG
    }
    total = 0
    for beam, data in loaded.items():
        phase = np.asarray(data["phase_rad"], dtype=np.float64)
        amplitude = np.asarray(data["theory_amplitude"], dtype=np.float64)
        if phase.shape != (y.size, x.size) or amplitude.shape != phase.shape:
            raise ValueError(f"Unexpected phase/amplitude shape in {SOURCE_FILES[beam]}.")
        if not np.all(np.isin(np.unique(amplitude), (0.0, 1.0))):
            raise ValueError(f"{beam} source is not hard-truncated (amplitude must be 0/1).")

        for period_um in PERIODS_UM:
            period_m = period_um * 1e-6
            for angle_deg in ANGLES_DEG:
                theta = np.deg2rad(angle_deg)
                carrier = (2.0 * np.pi / period_m) * (
                    X * np.cos(theta) + Y * np.sin(theta)
                )
                cgh = 0.5 * (1.0 + amplitude * np.cos(carrier - phase))
                gray = np.rint(np.clip(cgh, 0.0, 1.0) * 255.0).astype(np.uint8)
                # Rotate the full CGH image around its center, counterclockwise.
                rotated_gray = np.rot90(gray, k=1).copy()
                rotated_amplitude = np.rot90(amplitude, k=1)
                if not np.all(rotated_gray[rotated_amplitude == 0.0] == 128):
                    raise RuntimeError("Hard-cut regions must remain uniform gray 128.")
                filename = (
                    f"{beam}_T{period_um}um_theta{angle_deg}deg_"
                    f"{ROTATION_SUFFIX}.bmp"
                )
                Image.fromarray(rotated_gray, mode="L").save(OUTPUT_DIR / filename)
                total += 1

    actual = sorted(name for name in names if (OUTPUT_DIR / name).is_file())
    if len(actual) != 20 or set(actual) != names:
        raise RuntimeError(f"Expected exactly 20 BMP outputs; found {len(actual)} files.")
    if any(Path(name).suffix.lower() != ".bmp" for name in actual):
        raise RuntimeError("The output directory contains a non-BMP file.")

    print(f"Generated {total} grayscale BMPs in {OUTPUT_DIR}")
    print(f"Grid: {x.size} x {y.size}, pixel pitch: {PIXEL_PITCH_M * 1e6:g} um")
    print(f"Periods (um): {PERIODS_UM}; angles (deg): {ANGLES_DEG}")
    print("Rotation: 90 degrees counterclockwise about the image center.")
    print("Each parameter pair has self_accelerating and straight_reference CGHs.")
    for filename in actual:
        print(filename)


if __name__ == "__main__":
    main()
