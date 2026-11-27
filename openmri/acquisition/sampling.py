from __future__ import annotations
import numpy as np
from numpy.typing import NDArray

def generate_sampling_mask(
        height:int,
        width:int,
        acceleration: float=4.0,
        pattern:str="cartesian_vd",
        acs_fraction: float=0.12,
        seed: int=12,
)->NDArray[np.float64]:
    """Generate a deterministic 2D k-space sampling mask M in { 0.0 , 1.0 }."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((height,width),dtype=np.float64)
    cy,cx = height //2,width//2
    acs_half = max(2,round(height*acs_fraction/2.0))

    if pattern == "cartesian_uniform":
        step = max(1,round(acceleration))
        for y in range(height):
            if abs(y-cy)<=acs_half or y%step ==0 or acceleration <= 1.05:
                mask[y,:] = 1.0

    elif pattern == "cartesian_vd":
        selected = np.zeros(height,dtype=bool)
        selected[max(0,cy-acs_half):min(height,cy+acs_half+1)] = True
        target = max(int(selected.sum()),round(height/max(1.0,acceleration)))
        while int(selected.sum())< target:
            y = int(round(cy+rng.normal(0.0,height*0.24)))
            if 0<=y < height:
                selected[y] = True
        mask[selected,:] = 1.0
    elif pattern =="radial":
        num_spokes = max(8,round((height*np.pi)/(2.0*max(1.0,acceleration))))
        golden_angle = np.pi *(3.0-np.sqrt(5.0))
        steps = np.linspace(-max(height,width),max(height,width),max(height,width)*4)
        for s in range(num_spokes):
            theta = s* golden_angle
            kx = np.rint(cx+steps*np.cos(theta)).astype(int)
            ky = np.rint(cy+steps*np.sin(theta)).astype(int)
            valid = (kx>=0) & (kx < width) & (ky>=0)& (ky<height)
            mask[ky[valid],kx[valid]] = 1.0
        yy, xx = np.ogrid[:height,:width]
        mask[np.hypot(xx - cx,yy - cy) <= max(3.0,acs_half*0.8)] = 1.0
    elif pattern == "spiral":
        total_pts = round((height*width)/max(1.0,acceleration))
        arms = max(4,round(18.0/max(1.0,acceleration*0.65)))
        pts_per_arm = max(64,round(total_pts/arms))
        max_r = min(cx,cy)
        frac = np.linspace(0.0,1.0,pts_per_arm)
        r = max_r * (frac**0.78)
        for a in range(arms):
            theta = (2.0 * np.pi * a / arms) + frac * 6.5 * np.pi
            kx = np.rint(cx + r * np.cos(theta)).astype(int)
            ky = np.rint(cy + r * np.sin(theta)).astype(int)
            valid = (kx >= 0) & (kx < width) & (ky >= 0) & (ky < height)
            mask[ky[valid], kx[valid]] = 1.0
        yy, xx = np.ogrid[:height, :width]
        mask[np.hypot(xx - cx, yy - cy) <= max(3.0, acs_half * 0.75)] = 1.0
    else:
        raise ValueError(f"Unknown sampling pattern '{pattern}'.")

    return mask
