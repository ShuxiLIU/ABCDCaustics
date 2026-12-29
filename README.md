# ABCDCaustics

Numerical code accompanying *Optical caustics in non-axisymmetric ABCD systems*
by Shuxi Liu, Chenglin Xing, and Daomu Zhao.

| File | Purpose |
| --- | --- |
| `Fig2/simulate_theoretical_caustic_intensity.py` | Simulates axicon diffraction through a cylindrical lens and plots the analytical caustic. |
| `Fig2/generate_burch_axicon_holograms.py` | Generates an axicon Burch hologram with uniform amplitude. |
| `Fig4/self_accelerating_phase.py` | Constructs source ellipses, reconstructs the inverse-designed phase, and simulates propagation. |
| `Fig4/generate_burch_inverse_cgh.py` | Generates the accelerating focal-line phase and hologram. |
| `Fig4/generate_burch_straight_focus_cgh.py` | Generates the straight focal-line reference phase and hologram. |
| `Fig4/create_fig4_subfigures_ab.py` | Simulates the straight and accelerating fields and creates Fig. 4(a,b). |
| `Fig5/generate_fig5_angle_misalignment.py` | Simulates cylindrical-lens angular misalignment and creates numerical panels. |
| `Fig5/main_lobe_metrics.py` | Measures focal-core radius and noncircularity. |

The Fig. 4 holograms use unit amplitude inside the designed aperture and zero
outside, with a 24 µm carrier period and a 90° carrier angle. Exported hologram
images are rotated 90° counterclockwise to match the experimental display;
phase datasets retain the original design coordinates for propagation.

The `tests` folder contains numerical checks. This code is released under the
[MIT License](LICENSE).
