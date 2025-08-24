import os
import pandas
from torch.utils.data import Dataset
import cv2
import torch
import numpy as np
import random
from sklearn.model_selection import train_test_split, KFold

from config import *

gpu = torch.device("cuda")

print(f'dataset.py device :{gpu}')
class AnnotatedSet(Dataset):
    
    def __init__(self, labels, image_paths):
        
        self.labels = labels
        self.image_paths = image_paths
        self.callsign = "Annotated Set"
        
        # Load images into memory during initialization
        self.images = [self.load_image(path) for path in image_paths]
        
        # Calculate Distribution
        num_positive = sum(1 for l in labels if l) / len(labels)
        self.distribution = [num_positive, 1 - num_positive]
    
    def load_image(self, path):
        """Load and preprocess an image from a file path."""
        image = cv2.imread(path)
        if image is not None:
            image = torch.nn.functional.normalize(torch.Tensor(image))
            image = torch.swapaxes(image, 0, 2)
        return image
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        """Retrieve the preloaded image and label."""
        image = self.images[idx].to(gpu)
        label = torch.Tensor([self.labels[idx]]).to(gpu)
        return image, label

class PatientSet(Dataset):
    
    def __init__(self, patients):
        
        self.patients = patients
    
    def __len__(self):
        return len(self.patients)
    
    def __getitem__(self, idx):
        patient = self.patients[idx]
        
        images = []
        
        paths = patient["images"]
        
        random.shuffle(paths)
        
        paths = paths[:int(len(paths)/2)]
        
        for img in paths[:1000]:
            
            image = cv2.imread(img)
            
            if image is None: continue
            
            image = cv2.resize(image, (256, 256))  # Resize each image to 256x256
            
            image = torch.nn.functional.normalize(torch.Tensor(image))
        
            image = torch.swapaxes(image, 0, 2)
            
            images.append(image)
        print(patient['patient_id']) 
        return patient, torch.stack(images).to(gpu)




label_df = pandas.read_excel(patch_labels_path)

def load_folder(source, image_collector, label_collector):
    
    patient_id = source[:-2] # from B22-91-1, extract B22-91
    patient_df = label_df[label_df['Pat_ID'] == patient_id]
    
    if patient_df.shape[0] <= 0: 
        healthy_patient = True
        patch_label = -1
    else: healthy_patient = False
    
    if not os.path.isdir(annotated_set / source):
        return
                
    for f in os.listdir(annotated_set / source):

        if not f[-4:] == ".png": continue
        
        patch_nr = int(f[:5])
        
        try:
        
            if not healthy_patient:
        
                patch_label = patient_df[patient_df['Window_ID']==patch_nr].iloc[0]["Presence"]
        
        except Exception as exp: 
            print(f"Couldn't find annotation of patch {patch_nr} of patient {patient_id}. Error: {exp}")
            continue
        
        image_file = os.path.join(annotated_set, source,f)
        
        if patch_label == -1 or healthy_patient:
                
            label_collector.append(0)
            image_collector.append(image_file)
            
        if patch_label == 1:
            
            label_collector.append(1)
            image_collector.append(image_file)

def init_patchtrain_set(train_folders=None, validation_folders=None):
    
    # Reading filanems and labels from folders
    
    train_images, val_images = [], []
    train_labels, val_labels = [], []

    patient_folders = os.listdir(annotated_set)
    
    if not train_folders and not validation_folders:
        train_folders, validation_folders = train_test_split(patient_folders, train_size=.7, test_size=.3)

    for folder in patient_folders:
        if folder[:-2] in train_folders:
            load_folder(folder, train_images, train_labels)
            
    for folder in patient_folders:
        if folder[:-2] not in train_folders:
            load_folder(folder, val_images, val_labels) 
     
    train_set = AnnotatedSet(train_labels, train_images)
    val_set = AnnotatedSet(val_labels, val_images)
    
    return train_set, val_set

def init_patient_set(selected_patients=None, excluded_patients=None, folder=cropped_set):
    
    patient_df = pandas.read_csv(patient_diagnosis_path)
            
    # Reading filanems and labels from folders
    
    patients = []    
    
    for root, _, files in os.walk(folder):
        
        patient_id = os.path.basename(root)[:-2] # from B22-91-1, extract B22-91
        
        if selected_patients and not patient_id in selected_patients: continue
        if excluded_patients and patient_id in excluded_patients: continue
        
        try:
        
            patient_info = patient_df[patient_df['CODI']==patient_id].iloc[0]
            diagnosis = 0 if patient_info["DENSITAT"] == "NEGATIVA" else 1
            
            current_patient = {"patient_id":patient_id,
                            "density": patient_info["DENSITAT"],
                            "label": diagnosis,                               
                            "images": []
                            }
        
            for f in files:

                if not f[-4:] == ".png": continue
                
                image_file = os.path.join(root,f)
                
                current_patient["images"].append(image_file)
                
            if len(current_patient["images"]) > 0:
                
                patients.append(current_patient)
                
        except Exception as e:
            print("Exception:", e)
    
    return PatientSet(patients)

def init_k_fold_set(mode):
    
    with open(common_patients, "r") as f: 
        patients = f.read().split()
        
    kf = KFold(n_splits=5)
    
    dataset_splits = [] # [(train_1, test1), (train2, test2) ...]
    

    for train_index, test_index in kf.split(patients):

        train_index = [patients[idx] for idx in train_index]
        test_index = [patients[idx] for idx in test_index]
        
        if mode=="Patients":
        
            train_set = init_patient_set(selected_patients=train_index)
            test_set = init_patient_set(excluded_patients=train_index)
        
        if mode=="Patches":
            
            train_set, test_set = init_patchtrain_set(train_index, test_index)
        
        dataset_splits.append((train_set, test_set))
    
    return dataset_splits

if __name__ == '__main__':
    
    patch_datasplits = init_k_fold_set(mode="Patches")
    patient_datasplits = init_k_fold_set(mode="Patients")
    
    for i, (train, test) in enumerate(patch_datasplits):
    
        print(i, len(train), len(test))
        
    for i, (train, test) in enumerate(patient_datasplits):
    
        print(i, len(train), len(test))

    exit()
    
    patient_set = init_patient_set()
    
    print(patient_set.patients[:4])
    
    train_set, val_set = init_patchtrain_set()
    
    print("Train Set - Positive Labels:", train_set.distribution[0], "Negative Labels:", train_set.distribution[1], "Total Labels:", len(train_set.labels))
    
    print("Validation Set - Positive Labels:", val_set.distribution[0], "Negative Labels:", val_set.distribution[1], "Total Labels:",  len(val_set.labels))
    
    
    image, label = train_set.__getitem__(1)
    print("Label:", label)
    print("Image:", image.shape)