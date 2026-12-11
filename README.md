# ABCDCaustics

Numerical code accompanying **Optical caustics in non-axisymmetric ABCD systems**
by Shuxi Liu, Chenglin Xing, and Daomu Zhao.

This repository contains forward caustic prediction, inverse phase design,
Burch amplitude holograms, and numerical sensitivity to cylindrical-lens
orientation. Experimental images, experimental data processing, manuscript
files, and Blender models/scripts are outside the scope of this release.

## Install

Use Python 3.11 or later. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Validated locally with Python 3.13.5, NumPy 2.3.4, SciPy 1.16.3,
Matplotlib 3.10.0, Pillow 11.1.0, and Plotly 5.24.1.

## Reproduce the numerical examples

Run these commands from the repository root, in the order shown. All outputs
are created under `outputs/`; no precomputed datasets are required.

```sh
# Fig. 2: forward diffraction and analytical caustic overlays; optional DAT exports.
python Fig2/simulate_theoretical_caustic_intensity.py

# Fig. 2: axicon amplitude holograms and an optional Gaussian-compensated variant.
python Fig2/generate_burch_axicon_holograms.py

# Fig. 4: reconstruct the accelerating and straight phases on 1200 x 1200 grids.
python Fig4/generate_burch_inverse_cgh.py
python Fig4/generate_burch_straight_focus_cgh.py --phase-only

# Fig. 4(a,b): phase panels and Fresnel-simulated intensity trajectories.
python Fig4/create_fig4_subfigures_ab.py

# Fig. 5(b,c): azimuthal mismatch sweep and bright-core morphology metrics.
python Fig5/generate_fig5_angle_misalignment.py
```

Additional examples:

```sh
# Twenty holograms: two fields, two carrier periods, five carrier angles.
# Each exported image is rotated 90 degrees counterclockwise for display.
python Fig4/generate_burch_cgh_batch.py

# Straight-line propagation scan, also regenerating its phase and hologram.
python Fig4/generate_burch_straight_focus_cgh.py

# Optional inverse-design diagnostic with a tapered outer guard band.
python Fig4/self_accelerating_phase.py

# Fig. 1: tensor-ABCD ray illustration and an offline interactive HTML viewer.
# This conceptual example uses arbitrary display units.
python Fig1/figure_density.py
```

The paper's Fig. 4 results use the **hard apertures** produced by the two
`generate_burch_*_cgh.py` commands. The standalone `self_accelerating_phase.py`
example instead extends the source family to 52 cm and tapers its outer edge;
it is an optional diagnostic, not the input used for Fig. 4(a,b) or Fig. 5.

## Code map

| Code | Purpose |
| --- | --- |
| `Fig1/figure_density.py` | Coupled 4 x 4 ray transfer, Jacobian caustics, ray density, HTML viewer |
| `Fig2/simulate_theoretical_caustic_intensity.py` | Exact scalar angular-spectrum diffraction, analytical axicon caustics, OpticStudio Grid Phase export |
| `Fig2/generate_burch_axicon_holograms.py` | Axicon CGHs, amplitude compensation, selected-order diagnostics |
| `Fig4/self_accelerating_phase.py` | Elliptical source contours, input-to-focus inversion, masked least-squares phase integration, Fresnel propagation |
| `Fig4/generate_burch_inverse_cgh.py` | Accelerating phase and hard-aperture CGH |
| `Fig4/generate_burch_straight_focus_cgh.py` | Straight reference phase, hard-aperture CGH, optional propagation scan |
| `Fig4/generate_burch_cgh_batch.py` | Carrier-period/angle variants of the paired CGHs |
| `Fig4/create_fig4_subfigures_ab.py` | Purely simulated phase and trajectory panels |
| `Fig5/generate_fig5_angle_misalignment.py` | Rotated-lens propagation, numerical panels, threshold/window diagnostics |
| `Fig5/main_lobe_metrics.py` | Bright-core radius, noncircularity, fragmentation, diagnostic plots |

## Conventions and limits

- Lengths are in **meters**, except the forward Fig. 2 simulator, which uses
  **millimeters**, and the conceptual Fig. 1 example. Phase is in radians.
  All propagation distances are measured from the input modulation plane;
  the cylindrical lens is at 5 cm, with a focal length of 10 cm.
- The wavelength is 532 nm. Inverse examples use 8 micrometer pixel pitch,
  cone slope 0.0055, and a target interval of 5–50 cm. The accelerating
  trajectory is `F(z)=0.005*z`, `G(z)=0.005*z**2`, with `z` in meters.
- The inverse phase satisfies `grad(Phi)=k*B^-1*(r_target-A*r0)`. The source
  contours must be nested and the relevant `B` block invertible. Root positions
  are interpolated between sampled contours; phase is reconstructed by fitting
  neighboring-pixel differences with one phase value fixed. The saved
  `phase_difference_rms_rad` reports the reconstruction residual per edge.
- Holograms use `H=[1+A*cos(carrier-Phi)]/2`. Select the **negative carrier**
  Fourier order to recover `A*exp(+i*Phi)` with the standard FFT convention.
  Outside a hard pupil, `A=0` gives gray level 128, not a black CGH pixel.
  Wave simulations propagate the ideal selected order without its common
  amplitude factor of 1/4; they do not model the full filtering apparatus.
- Fig. 4 and Fig. 5 use paraxial Fresnel propagation. Fig. 2 uses the exact
  scalar angular spectrum with the global carrier phase removed. Its analytical
  overlay is omitted at `z=l+f=150 mm`, where that parametrization is singular.
  The Fig. 2 input is a square-clipped Gaussian amplitude with a 4 mm radius;
  the optional CGH compensation trial assumes a separate 6 mm Gaussian radius.
- Fig. 5 defines the bright core as `J=max(I-0.5*I_peak,0)`, retaining all bright
  components. Cubic interpolation refines integration, not optical resolution.
  Each displayed transverse plane is normalized to its own peak, so these
  panels do not compare absolute intensity along propagation.
- The default 4x padding gives 4800 x 4800 propagation grids for Fig. 4/5.
  These runs need several GB of RAM and can take several minutes. Padding
  reduces FFT wraparound but does not prove spatial or infinite-domain
  convergence. Adjust sampling and padding when changing physical parameters.

For a smaller forward run use `--grid-size 512 --skip-phase-export`.
Fig. 2's `--padding-factor` increases its FFT domain at fixed sampling.
For Fig. 5, `--diagnostics-only` saves selected bright-core checks,
`--check-window` compares whole-field moments on larger windows, and
`--plots-only` reuses a completed sweep. For Fig. 4, `--render-only` reuses
saved intensity slices. Use matching parameters when reusing cached results.

## Verification

```sh
python -m unittest discover -s tests -v
```

The tests check symplectic ray transfer, the caustic Jacobian, contour inversion,
phase integration against a known polynomial phase, trajectory isolation,
Fresnel power conservation, diffraction-order phase sign, and bright-core
shape metrics. They do not require experimental data or generated datasets.

Release validation also reran the full-sized examples: the forward intensity
image, paired 1200 x 1200 phase/CGH arrays, twenty carrier-variant holograms,
Fig. 4 intensity slices, and all 328 Fig. 5 metric rows and 40 saved intensity
planes matched the original project results exactly. The accelerating and
straight phase-difference RMS residuals were respectively 2.82e-6 and
2.75e-6 rad. These comparisons establish preservation of the supplied examples;
parameter changes still require their own sampling and convergence checks.

## License

[MIT](LICENSE). If you use the code in research, please cite the accompanying
paper by its title and authors above.
