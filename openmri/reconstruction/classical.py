"""Classical and iterative MRI reconstruction algorithms.

References:
    - Pruessmann et al. (1999), SENSE: Sensitivity encoding for fast MRI, Magn. Reson. Med.
    - Griswold et al. (2002), GRAPPA, Magn. Reson. Med.
    - Lustig et al. (2007), Sparse MRI, Magn. Reson. Med.
    - Beck & Teboulle (2009), FISTA, SIAM J. Imaging Sci.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from openmri.core.complex import ifft2c, validate_complex_array
from openmri.core.operators import SenseForwardOperator
from openmri.reconstruction.base import BaseReconstructor, ReconstructionOutput

class ZeroFilledReconstructor(BaseReconstructor):
    """Zero-filled adjoint SENSE / IFFT baseline."""

    def reconstruct(self, kspace_coils, mask, sensitivities):
        k = validate_complex_array(kspace_coils,name="kspace_coils",min_ndim=3)
        op = SenseForwardOperator(sensitivities,mask)
        img = op.adjoint(k)
        return ReconstructionOutput(image=img,method="zero_filled")

class CGSenseReconstructor(BaseReconstructor):
    """Conjugate-Gradient SENSE solving (A^H W A + lambda I) x = A^H W y"""

    def __init__(self,iterations:int= 18,reg_lambda:float = 0.005,line_weights:NDArray[np.float64] |None = None,)->None:
        self.iterations = iterations
        self.reg_lambda = reg_lambda
        self.line_weights = line_weights

    def reconstruct(self, kspace_coils, mask, sensitivities):
        y = validate_complex_array(kspace_coils,name="kspace_coils",min_ndim=3)
        op = SenseForwardOperator(sensitivities,mask,line_weights=self.line_weights)
        b = op.adjoint(y)
        x = b.copy()

        def normal_eq(v:NDArray[np.complex128])->NDArray[np.complex128]:
            out = op.normal(v)
            if self.reg_lambda > 0.0:
                out = out+self.reg_lambda*v
            return out

        r = b - normal_eq(x)
        p = r.copy()
        rs_old = float(np.real(np.vdot(r,r)))
        b_norm = max(1e-12,float(np.linalg.norm(b)))
        residuals = [np.sqrt(rs_old)/b_norm]

        for _ in range(self.iterations):
            if rs_old < 1e-14:
                break
            ap = normal_eq(p)
            p_ap = float(np.real(np.vdot(p, ap)))
            if p_ap <= 1e-15:
                break
            alpha = rs_old / p_ap
            x = x + alpha * p
            r = r - alpha * ap
            rs_new = float(np.real(np.vdot(r, r)))
            p = r + (rs_new / max(1e-15, rs_old)) * p
            rs_old = rs_new
            residuals.append(np.sqrt(rs_old) / b_norm)

        return ReconstructionOutput(
            image=x,
            method="cg_sense",
            convergence_residuals=residuals,
            metadata={"iterations": len(residuals) - 1, "reg_lambda": self.reg_lambda},
        )

def _tv_proximal(img: NDArray[np.complex128], tau: float) -> NDArray[np.complex128]:
    out = img.copy()
    avg = 0.25 * (img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:])
    diff = img[1:-1, 1:-1] - avg
    mag = np.abs(diff)
    shrink = np.where(mag > 1e-12, np.maximum(0.0, mag - tau) / np.maximum(1e-12, mag), 0.0)
    out[1:-1, 1:-1] = avg + diff * shrink
    return out

class FistaTvReconstructor(BaseReconstructor):
    """Compressed Sensing FISTA minimizing 0.5 ||A x - y||_2^2 + tv_weight * TV(x)."""
    def __init__(self,iterations:int=24,tv_weight:float = 0.015,step_size: float = 0.85)->None:
        self.iterations = iterations
        self.tv_weight = tv_weight
        self.step_size = step_size

    def reconstruct(self, kspace_coils, mask, sensitivities):
        y = validate_complex_array(kspace_coils,name="kspace_coils",min_ndim=3)
        op = SenseForwardOperator(sensitivities, mask)
        a_hy = op.adjoint(y)
        x = a_hy.copy()
        y_mom = x.copy()
        t = 1.0
        b_norm = max(1e-12,float(np.linalg.norm(a_hy)))
        residuals = [0,1]

        for _ in range(self.iterations):
                grad = op.normal(y_mom) - a_hy
                z = y_mom - self.step_size * grad
                x_next = _tv_proximal(z, self.tv_weight * self.step_size)
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
                y_mom = x_next + ((t - 1.0) / t_next) * (x_next - x)
                x = x_next
                t = t_next
                residuals.append(float(np.linalg.norm(grad)) / b_norm)

        return ReconstructionOutput(
            image=x,
            method="fista_tv",
            convergence_residuals=residuals,
            metadata={"iterations": self.iterations, "tv_weight": self.tv_weight},
        )

class GrappaAcsReconstructor(BaseReconstructor):
    """Autocalibrating k-space interpolation baseline followed by sensitivity-weighted combination."""

    def reconstruct(self, kspace_coils, mask, sensitivities):
        k = validate_complex_array(kspace_coils, name="kspace_coils", min_ndim=3).copy()
        c_num, h, w = k.shape
        sampled_rows = np.where(mask.sum(axis=1) > 0)[0]
        if len(sampled_rows) >= 2:
            for y in range(h):
                if mask[y].sum() > 0:
                    continue
                idx = np.searchsorted(sampled_rows, y)
                if 0 < idx < len(sampled_rows):
                    y_up, y_dn = sampled_rows[idx - 1], sampled_rows[idx]
                    d_up, d_dn = y - y_up, y_dn - y
                    w_up, w_dn = d_dn / (d_up + d_dn), d_up / (d_up + d_dn)
                    decay = np.exp(-0.08 * min(d_up, d_dn))
                    k[:, y, :] = decay * (w_up * k[:, y_up, :] + w_dn * k[:, y_dn, :])

        coil_imgs = ifft2c(k)
        combined = np.sum(np.conj(sensitivities) * coil_imgs, axis=0)
        return ReconstructionOutput(image=combined, method="grappa_acs")

