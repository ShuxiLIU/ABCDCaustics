"""Operational bright-core definition and rotation-invariant shape metrics.

A diffracted, split focus has no unique, threshold-free main-lobe boundary.
We therefore define the bright core explicitly by J=max(I-t*I_peak,0), with
one fixed t=0.5 for every angle and propagation plane. All surviving bright
components are retained, and fragmentation is reported rather than hidden.
Metrics are integrated on a polar grid about the J-weighted centroid, using
cubic interpolation of the original intensity. This refines quadrature, not
the native optical resolution. Diagnostics expose the selected region.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THRESHOLD = 0.5
ANGULAR_SAMPLES = 720
RADIAL_SUBDIVISIONS = 4
RANDOM_SEED = 20261203


def diagnostic_cases(angles, distances, seed=RANDOM_SEED):
    """Eight reproducible cases, stratified across mismatch and distance.

    One random late plane is shared by 0 and 0.5 deg, giving a matched pair.
    Remaining cases are randomly selected from low, medium and high mismatch.
    """
    rng = np.random.default_rng(seed)
    angles = np.asarray(angles)
    distances = np.asarray(distances)
    late = distances[distances >= 35]
    plane = int(rng.choice(late if len(late) else distances))
    cases = {(float(a), plane) for a in (0.0,0.5) if a in angles}
    for group in [(0.1, 0.2), (1., 2.), (5., 10.)]:
        options = [float(a) for a in group if a in angles]
        available=sum((a,int(z)) not in cases for a in options for z in distances)
        for _ in range(min(2,available)):
            while True:
                case = (float(rng.choice(options)), int(rng.choice(distances)))
                if case not in cases:
                    cases.add(case)
                    break
    return sorted(cases)


class MainLobeAnalyzer:
    def __init__(self, axis_m, threshold=THRESHOLD):
        if not 0 < threshold < 1:
            raise ValueError("The bright-core threshold must lie between 0 and 1.")
        self.axis_mm = np.asarray(axis_m, dtype=float) * 1000
        self.pitch_mm = float(self.axis_mm[1] - self.axis_mm[0])
        self.threshold = float(threshold)

    def analyze(self, intensity, keep_details=False):
        I = np.asarray(intensity)
        peak_native = float(I.max())
        high_y, high_x = np.nonzero(I >= self.threshold * peak_native)
        margin = 4
        y0, y1 = int(high_y.min())-margin, int(high_y.max())+margin+1
        x0, x1 = int(high_x.min())-margin, int(high_x.max())+margin+1
        if min(x0, y0) < 0 or x1 > I.shape[1] or y1 > I.shape[0]:
            raise ValueError("The bright core reaches the analysis-window edge; enlarge it.")
        roi = np.asarray(I[y0:y1, x0:x1], dtype=float)
        xs, ys = self.axis_mm[x0:x1], self.axis_mm[y0:y1]
        coeff = ndimage.spline_filter(roi, order=3)
        native_J = np.maximum(roi - self.threshold*peak_native, 0.)
        cx = float(native_J.sum(axis=0) @ xs / native_J.sum())
        cy = float(native_J.sum(axis=1) @ ys / native_J.sum())
        theta = np.arange(ANGULAR_SAMPLES) * (2*np.pi/ANGULAR_SAMPLES)
        radial_step = self.pitch_mm / RADIAL_SUBDIVISIONS

        for _ in range(3):
            radius_limit = max(np.hypot(x-cx,y-cy) for x in [xs[0],xs[-1]]
                               for y in [ys[0],ys[-1]])
            radius = np.arange(radial_step/2, radius_limit, radial_step)
            xx = cx + radius[:,None]*np.cos(theta)[None,:]
            yy = cy + radius[:,None]*np.sin(theta)[None,:]
            coords = np.array([(yy-ys[0])/self.pitch_mm,
                               (xx-xs[0])/self.pitch_mm])
            polar_I = ndimage.map_coordinates(coeff, coords, order=3,
                                              prefilter=False, mode="constant", cval=0.)
            polar_I = np.maximum(polar_I, 0.)
            peak = max(float(polar_I.max()), peak_native)
            polar_J = np.maximum(polar_I-self.threshold*peak, 0.)
            quadrature = polar_J*radius[:,None]
            weight = float(quadrature.sum())
            shift_x = float(np.sum(quadrature*(xx-cx))/weight)
            shift_y = float(np.sum(quadrature*(yy-cy))/weight)
            if np.hypot(shift_x,shift_y) < self.pitch_mm*1e-4:
                break
            cx += shift_x
            cy += shift_y

        radius_rms = float(np.sqrt(np.sum(quadrature*radius[:,None]**2)/weight))
        radial_average = polar_J.mean(axis=1)
        denominator = float(np.sum(polar_J**2*radius[:,None]))
        residual = polar_J-radial_average[:,None]
        noncircularity = float(np.sqrt(np.sum(residual**2*radius[:,None])/denominator))
        core_J = np.maximum(roi-self.threshold*peak, 0.)
        labels, count = ndimage.label(core_J>0, structure=np.ones((3,3)))
        result = {
            "main_lobe_radius_mm": radius_rms,
            "main_lobe_noncircularity": noncircularity,
            "main_lobe_centroid_x_mm": cx,
            "main_lobe_centroid_y_mm": cy,
            "main_lobe_component_count_native": int(count),
            "main_lobe_state": "single" if count == 1 else "fragmented",
            "main_lobe_peak_interpolated": peak,
            "main_lobe_peak_native": peak_native,
        }
        if keep_details:
            result["details"] = {"roi":roi,"xs":xs,"ys":ys,"J":core_J,
                                 "threshold":self.threshold*peak,"polar_J":polar_J,
                                 "radius":radius,"theta":theta,
                                 "radial_average":radial_average,
                                 "roi_indices":[y0,y1,x0,x1]}
        return result

    def save_diagnostic(self, intensity, result, path, angle, distance_cm):
        d = result["details"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), constrained_layout=True)
        a = self.axis_mm
        extent=[a[0]-self.pitch_mm/2,a[-1]+self.pitch_mm/2,
                a[0]-self.pitch_mm/2,a[-1]+self.pitch_mm/2]
        axes[0].imshow(intensity/result["main_lobe_peak_interpolated"],
                       extent=extent, origin="lower",cmap="inferno",vmin=0,vmax=1)
        axes[0].set(xlim=(-2,2),ylim=(-2,2),title="Context: linear intensity",
                    xlabel="x (mm)",ylabel="y (mm)")
        xs, ys = d["xs"],d["ys"]
        dense_half_pixel=self.pitch_mm/(2*RADIAL_SUBDIVISIONS)
        roi_extent=[xs[0]-dense_half_pixel,xs[-1]+dense_half_pixel,
                    ys[0]-dense_half_pixel,ys[-1]+dense_half_pixel]
        axes[0].plot([xs[0],xs[-1],xs[-1],xs[0],xs[0]],
                     [ys[0],ys[0],ys[-1],ys[-1],ys[0]],color="cyan",lw=.9)
        dense_x=np.linspace(0,len(xs)-1,(len(xs)-1)*RADIAL_SUBDIVISIONS+1)
        dense_y=np.linspace(0,len(ys)-1,(len(ys)-1)*RADIAL_SUBDIVISIONS+1)
        gx,gy=np.meshgrid(dense_x,dense_y)
        dense_I=ndimage.map_coordinates(ndimage.spline_filter(d["roi"],order=3),
                                        np.array([gy,gx]),order=3,prefilter=False)
        axes[1].imshow(dense_I/result["main_lobe_peak_interpolated"],origin="lower",
                       extent=roi_extent,cmap="inferno",vmin=0,vmax=1)
        axes[1].contour(xs[0]+dense_x*self.pitch_mm,ys[0]+dense_y*self.pitch_mm,
                        dense_I,levels=[d["threshold"]],colors=["cyan"],linewidths=.9)
        axes[1].plot(result["main_lobe_centroid_x_mm"],result["main_lobe_centroid_y_mm"],
                     "+",color="white",markersize=7)
        axes[1].set(title=f"Selected core: I > {self.threshold:g} peak\n"
                          f"{result['main_lobe_component_count_native']} native components",
                    xlabel="x (mm)",ylabel="y (mm)")
        residual=(d["polar_J"]-d["radial_average"][:,None])/d["polar_J"].max()
        im=axes[2].imshow(residual,origin="lower",aspect="auto",cmap="RdBu_r",
                         extent=[0,360,0,d["radius"][-1]],vmin=-1,vmax=1)
        axes[2].set(title="Departure from radial symmetry",
                    xlabel="Azimuth (deg)",ylabel="Radius (mm)")
        fig.colorbar(im,ax=axes[2],shrink=.7,label="(J - azimuthal mean) / J peak")
        fig.suptitle(f"delta = {angle:g} deg, z = {distance_cm:g} cm | "
                     f"R_main = {result['main_lobe_radius_mm']*1000:.1f} um, "
                     f"D_circ = {result['main_lobe_noncircularity']:.3f}",fontsize=13)
        fig.savefig(path,dpi=150)
        plt.close(fig)


def method_metadata(threshold=THRESHOLD):
    return {
        "core_definition":"J=max(I-t*I_peak,0), with one fixed t for every plane and angle. All bright components are retained; after splitting the metric describes the bright focal core, not one arbitrarily selected peak.",
        "threshold_fraction":threshold,
        "radius":"Intensity-excess-weighted RMS distance from the J-weighted centroid; R_main^2=integral(r^2*J)/integral(J).",
        "noncircularity":"D_circ=sqrt(integral[(J(r,theta)-mean_theta(J))^2*r dr dtheta]/integral[J(r,theta)^2*r dr dtheta]); dimensionless, between 0 and 1, sensitive to fourfold patterns as well as ellipticity.",
        "centering":"J-weighted centroid, refined on the polar quadrature grid.",
        "angular_samples":ANGULAR_SAMPLES,
        "radial_step_um":8/RADIAL_SUBDIVISIONS,
        "interpolation":"Cubic interpolation of native 8 um intensity samples; interpolation refines quadrature, not the optical resolution.",
        "limitations":"The main-lobe boundary is operational and threshold-dependent. Native sampling gives a small nonzero circularity floor. Inspect saved diagnostic selections and threshold sensitivity before treating split patterns as one main lobe.",
    }
