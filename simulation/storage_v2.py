"""Experimental four-face linear surface storage routing on square cells."""
import numpy as np


def route(elevation_m, cell_m, rain_mm_h, *, interval_s=3600, step_s=60,
          initial_m=0, infiltration_mm_h=0, drain_mm_h=0, diffusivity_m2_s=1):
    z = np.asarray(elevation_m, dtype=float)
    rain = np.asarray(rain_mm_h, dtype=float)
    if z.ndim != 2 or not z.size or not np.isfinite(z).all():
        raise ValueError("A complete finite terrain grid is required")
    if rain.ndim != 1 or not rain.size or not np.isfinite(rain).all() or np.any(rain < 0):
        raise ValueError("Supply nonnegative finite interval rates")
    if not all(np.isfinite([cell_m, step_s, interval_s, diffusivity_m2_s])) or min(cell_m, step_s, interval_s)<=0 or diffusivity_m2_s<0:
        raise ValueError("Invalid routing constants")
    if diffusivity_m2_s * step_s / cell_m**2 > .25:
        raise ValueError("Reduce step for explicit routing stability")
    depth, inf, drain = [np.broadcast_to(np.asarray(v,dtype=float), z.shape).copy()
                         for v in (initial_m,infiltration_mm_h,drain_mm_h)]
    if any(not np.isfinite(a).all() or (a<0).any() for a in (depth,inf,drain)):
        raise ValueError("Invalid initial water or sink rate")
    area = cell_m**2
    initial = depth.sum()*area
    removed = drained = 0.
    for rate in rain:
        remaining = interval_s
        while remaining > 0:
            dt = min(remaining,step_s)
            remaining -= dt
            depth += rate*dt/3600000
            loss = np.minimum(depth,inf*dt/3600000)
            depth -= loss
            removed += loss.sum()*area
            loss = np.minimum(depth,drain*dt/3600000)
            depth -= loss
            drained += loss.sum()*area
            surface = z+depth
            # Each donor may send at most one quarter of its depth per face.
            factor = diffusivity_m2_s*dt/area
            fx = np.clip(-np.diff(surface,axis=1)*factor,-depth[:,1:]/4,depth[:,:-1]/4)
            fy = np.clip(-np.diff(surface,axis=0)*factor,-depth[1:]/4,depth[:-1]/4)
            depth[:,:-1] -= fx
            depth[:,1:] += fx
            depth[:-1] -= fy
            depth[1:] += fy
            np.maximum(depth,0,out=depth)
    added = rain.sum()*interval_s/3600000*z.size*area
    storage = depth.sum()*area
    return depth, dict(initial_m3=initial,rain_m3=added,infiltration_m3=removed,
                       drainage_m3=drained,final_m3=storage,
                       residual_m3=initial+added-removed-drained-storage)

