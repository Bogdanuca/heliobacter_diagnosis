import os
from pathlib import Path
import json
import numpy as np

path = Path("./Results/v3")

evals = []
logs = []


for file in os.listdir(path):
    
    if not "_" in file: continue
    
    with open(path / file, "r") as f:
        
        log = json.loads(f.read())
        
        logs += [log]
        evals += [log["evaluation"]]
        
for key in evals[0]:
    
    print("key", key)
    
    if key in "run_settings": continue
    
    raw = np.array([eval[key] for eval in evals])
    
    
    if "matrix" in key:
        
        val_points = np.array([l["run_settings"]["val_points"] for l in logs])
        
        raw = [np.divide(r, val_p) for (r, val_p) in zip(raw,val_points)]
        
    av = np.average(raw, axis=0)
    std = np.std(raw, axis=0)

    print(av)
    print(std)
        
    if "matrix" in key:
            print(av, "±", std )
    else: print(f"{av:.3f} ± {std:.3f}") 