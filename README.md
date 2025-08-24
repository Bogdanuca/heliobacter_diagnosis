# heliobacter-diagnosis

This challenge addresses the detection of Helicobacter pylori a bacterium classified since 1994 as class 1 carcinogen to humans. By its highest specificity and sensitivity, the preferred diagnosis technique is the analysis of histological images with immunohistochemical staining, a process in which certain stained antibodies bind to antigens of the biological element of interest. This analysis is a time demanding task, which is currently done by an expert pathologist that visually inspects the digitized samples.

## Get Started

**On Linux**

```
cd heliobacter-diagnosis/
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**On Windows Power Shell**

```
cd heliobacter-diagnosis
python -m venv .venv
source .venv/Scripts/activate.ps1
pip install -r requirements.txt
```

The dataset is not provide with this repository. It must be downloaded [here](https://uab-my.sharepoint.com/personal/2073294_uab_cat/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F2073294%5Fuab%5Fcat%2FDocuments%2FMaterialsCursosAI4Health%2FChallenges%2FHelicoBacter%2FQuironDataBase%2F2024%2FCrossValidation&ga=1), then unzipped and inserted into this folder: *"./Data/CrossValidation/Annotated/*. 

Create a file [config.py](config.py), with below configuration (check that all paths and API keys are set up correctly).

```
from pathlib import Path

patient_diagnosis_path = Path("Data/PatientDiagnosis.csv")

patch_labels_path = Path("Data/CrossValidation/HP_WSI-CoordAnnotatedPatches.xlsx")

hold_out_set = Path("Data/HoldOut")

annotated_set = Path("Data/CrossValidation/Annotated")

crossval_set = Path("Data/CrossValidation")

model_path = Path("models")

diagnosis_file = Path("outputs/earthy-flower-16-diagnosis.txt")

WANDB_API = "219e2103e89fae548a65b68aa2a9f6b41547b0b2"
```


 Now try and run [dataset.py](dataset.py) to make sure that everything is initialized properly

```
python dataset.py
```

## Overview

All models are defined in [models.py](models/models.py).
Training and Evaluation of the PatchClassifier happens in [train.py](train.py).
Diagnosers are prepared and evaluated in [diagnose.py](diagnose.py).

The resulting evaluations are analyzed with [result_patchclassifier.py](Results/result_patchclassifier.py)  and  [result_diagnosers.py](Results/result_diagnosers.py)


Experiments are tracked with **Weights and Biases** (WandB). When running [train.py](train.py), a new WandB run is created and the results can be seen in a dashboard online.


## Dataset

Samples of 310 patients (healthy and infected) were taken and their relevant cells observed with a light microscopy. The heliobacter pylori appear with a brown color in the images. See an example here:

![Example Image](Data/example_image.png)

For the purpose training a Neural Network for Heliobacter diagnosis, patches of the large microscopic images have been preselected along the boundary of tissue.


### Annotated Dataset

A subset of patches has been annotated by an expert. It contains 1589 positive labels and 1462 negative labels, 3051 in total. The labels were assigned patch-wise for the occurrence of bacteria and not according to the diagnosis the patient: A sick patient's tissue can contain patches without bacteria.

### Cropped Dataset

This dataset hasn't been annotated patch-wise, but patient-level diagnoses can be used to get non-bacterial patches of healthy patients.

### HoldOut Dataset

Meant for testing our systems performance on patient-level diagnosis.

## Evaluation

confusion matrix is set up like this: 

[[tn, fp], [fn, tp]]