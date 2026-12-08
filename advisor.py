"""Budget-aware V1 search with OpenVINO ranking and simulator verification."""
from copy import deepcopy
import numpy as np
from game.interventions import INTERVENTIONS, is_valid_placement
from simulation.flood_engine import run_flood_simulation


def metrics(grid, result):
    depth = np.asarray(result["final_depth_grid_m"])
    pop = np.array([[t["population"] if t["tile_type"]=="house" else 0 for t in row] for row in grid])
    return int(pop[depth>=.45].sum()), int((depth>=.45).sum()), depth


def recommend(city, rainfall, budget, predictor, *, shortlist=8):
    working = deepcopy(city)
    base = working.export_grid()
    previous = metrics(base,run_flood_simulation(base,rainfall))
    actions = []
    for _ in range(2):
        candidates = []
        for y,row in enumerate(working.tiles):
            for x,tile in enumerate(row):
                for iv in INTERVENTIONS:
                    if is_valid_placement(iv.id,tile,budget)[0]:
                        changed = deepcopy(tile)
                        changed.apply_intervention(iv.id)
                        trial = [line.copy() for line in base]
                        trial[y][x] = changed.to_dict()
                        if predictor is None:
                            candidates.append(((0,),x,y,iv,trial))
                            continue
                        exposure,count,depth = metrics(trial,predictor.predict(trial,rainfall))
                        candidates.append(((exposure,count,float(depth.sum()),iv.cost),x,y,iv,trial))
        best = None
        for _,x,y,iv,trial in sorted(candidates,key=lambda c:c[0])[:shortlist]:
            exposure,count,depth = metrics(trial,run_flood_simulation(trial,rainfall))
            gain = previous[0]-exposure
            fewer = previous[1]-count
            # Reject new threshold crossings anywhere and require a measurable benefit.
            if gain<0 or fewer<0 or ((depth>=.45)&(previous[2]<.45)).any() or not (gain or fewer):
                continue
            score = (gain/iv.cost,fewer/iv.cost,-float(np.maximum(depth-previous[2],0).max()))
            if best is None or score>best[0]:
                best = score,x,y,iv,trial,(exposure,count,depth)
        if best is None:
            break
        _,x,y,iv,base,current = best
        actions.append(dict(action=iv.id,x=x,y=y,cost=iv.cost,avoided_exposure=previous[0]-current[0],
                            fewer_flooded=previous[1]-current[1],max_local_increase_mm=float(np.maximum(current[2]-previous[2],0).max()*1000)))
        working.get_tile(x,y).apply_intervention(iv.id)
        previous = current
        budget -= iv.cost
    return actions
