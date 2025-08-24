from models.models import PatchClassifier, TwoThreshDiagnoser, OneThreshDiagnoser, AttentionDiagnoser, DistributionDiagnoser
from dataset import init_k_fold_set, init_patient_set
from config import *
import json

model_path = model_path / "shawoll" / model_group_id

patient_datasplits = init_k_fold_set(mode="Patients")
print("Patient datasplits loaded.")

evaluations = []

for k in range(5):
    
    path = model_path / (str(model_group_id) + f"_{k}") / (str(model_group_id) +  f"_{k}.pt")

    classifier = PatchClassifier(weights=path)
    print(f"Loaded model Nr. {k} from {path}")
    
    train_patients, val_patients = patient_datasplits[k]
    
    attdiag = AttentionDiagnoser(classifier)
    attdiag.train(train_patients)
    
    distdiag = DistributionDiagnoser(classifier)
    distdiag.train(train_patients)
    
    onediag = OneThreshDiagnoser(classifier)
    twodiag = TwoThreshDiagnoser(classifier)

    twodiag.set_threshold(train_patients, (model_path, f"{k}_twodiag"))
    print("Threshold is set for TwoDiagnozer.")
    
    onediag.set_threshold(train_patients, (model_path, f"{k}_onediag"))
    print("Threshold is set for OneDiagnozer.")
    
    attdiag.set_threshold(train_patients, (model_path, f"{k}_attdiag"))
    print("Threshold is set for AttentionDiagnoser.")
    
    distdiag.set_threshold(train_patients, (model_path, f"{k}_distdiag"))
    print("Threshold is set for DistDiagnoser.")
    
    holdout_patients = init_patient_set(folder=holdout_set)
    print("Holdout patients loaded.")

    evaluations.append({
        "onethresh_holdout": onediag.eval(holdout_patients),
        "twothresh_holdout": twodiag.eval(holdout_patients),
        "attdiag_holdout": attdiag.eval(holdout_patients),
        "distdiag_holdout": distdiag.eval(holdout_patients),
        "onethresh_val": onediag.eval(val_patients),
        "twothresh_val": twodiag.eval(val_patients),
        "attdiag_val": attdiag.eval(val_patients),
        "distdiag_val": distdiag.eval(val_patients)
    })
    
    print("Evaluations: \n", evaluations[-1])

    with open(model_path / "evaluations.log", "w") as f:
        f.write(json.dumps(evaluations))
        
    train_patients = None
    val_patients = None