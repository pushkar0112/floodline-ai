"""Read-only audit of V1 held-out simulations and deployed models."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ai.flood_cnn import FloodCNN
from ai.flood_predictor import FloodPredictor

ROOT=Path(__file__).resolve().parent


def measure(truth,pred):
    error=pred-truth
    wet=truth>=.45
    alert=pred>=.45
    tp=np.count_nonzero(wet & alert)
    def ratio(n,d):
        return float(n/d) if d else None
    return dict(mse=float(np.mean(error**2)),mae_m=float(np.abs(error).mean()),
                rmse_m=float(np.sqrt(np.mean(error**2))),max_error_m=float(np.abs(error).max()),
                precision=ratio(tp,alert.sum()),recall=ratio(tp,wet.sum()),
                f1=ratio(2*tp,alert.sum()+wet.sum()),iou=ratio(tp,(wet|alert).sum()))


def main():
    with np.load(ROOT/"data/flood_dataset.npz") as ds:
        idx=ds["test_idx"]
        x,y,rain=ds["X"][idx],ds["y"][idx],ds["rainfall_mm"][idx]
    model=FloodCNN().eval()
    model.load_state_dict(torch.load(ROOT/"models/flood_cnn_best.pth",weights_only=True))
    torch.set_num_threads(8)
    with torch.no_grad():
        preds=np.concatenate([model(torch.from_numpy(batch)).numpy()[:,0] for batch in np.array_split(x,15)])
    land=x[:,6]<.5
    preds*=land
    deployed=FloodPredictor()
    session=ort.InferenceSession(str(ROOT/"models/flood_cnn.onnx"),providers=["CPUExecutionProvider"])
    diffs=np.zeros(2)
    for row,ref in zip(x,preds):
        arg=row[None]
        onn=session.run(None,{session.get_inputs()[0].name:arg})[0][0,0]
        ov=deployed.request.infer({0:arg})[deployed.output_port][0,0]
        diffs=np.maximum(diffs,[np.abs(ref-onn).max(),np.abs(ref-ov).max()])
    report=dict(samples=len(y),cnn=measure(y[land],preds[land]),
                uniform_rain_depth=measure(y[land],np.broadcast_to(rain[:,None,None]/1000,y.shape)[land]),
                onnx_max_m=diffs[0],openvino_max_m=diffs[1],rainfall_bins={})
    for low,high in [(0,1),(1,150),(150,350),(350,650),(650,1001)]:
        mask=land & ((rain>=low)&(rain<high))[:,None,None]
        report["rainfall_bins"][f"[{low},{high})"]=measure(y[mask],preds[mask])
    (ROOT/"results/v1_readonly_audit.json").write_text(json.dumps(report,indent=2))
    print(report["cnn"],report["uniform_rain_depth"],diffs)


if __name__=="__main__":
    main()
