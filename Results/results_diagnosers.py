# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %%
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd

#path = Path("val_threshold_full-k-diagnosis_log.json")
path = Path("v3/evaluations.log")

evals = []
logs = []

with open(path, "r") as f:
    
    log = json.loads(f.read())
    
results = []

for method in log[0]:
    
    diagnoser, dataset = method.split("_")
    
    for key in log[0][method]:
        
        print(method, "-", key)
        
        raw = np.array([eval[method][key] for eval in log])
        
        # if "matrix" in key:
        #     val_points = np.array([l["run_settings"]["val_points"] for l in logs])
        #     raw = [np.divide(r, val_p) for (r, val_p) in zip(raw,val_points)]

        

        av = np.average(raw, axis=0)
        std = np.std(raw, axis=0)
        
        if "matrix" in key:
            print(av, "±", std )
            continue
        
        print(f"{av*100:.0f} % ± {std*100:.0f} %")
        
        if key[4:] not in ["accuracy", "neg_recall", "pos_recall"]: continue

        for k in range(5):
            results.append({
                "k": k,
                "dataset": "holdout" if "holdout" in method else "cropped",
                "metric": key[4:],
                "diagnoser": diagnoser,
                "value": raw[k]
            })

print(results)

# %%
from plotnine import ggplot, aes, geom_point, geom_boxplot, facet_grid, theme
df = pd.DataFrame(results)
print(df)
print(df.index)

selection = df[df["dataset"] == "cropped"]

(
    ggplot(data=selection, mapping = aes(y="value")) + 
    geom_boxplot()  + 
    facet_grid("metric", "diagnoser", scales='free') + 
    theme(figure_size=(5, 4))
)

# %%
selection = df[df["diagnoser"] == "twothresh"]

(
    ggplot(data=selection, mapping = aes(y="value")) + 
    geom_boxplot()  + 
    facet_grid("metric", "dataset", scales='free') + 
    theme(figure_size=(5, 4))
)
