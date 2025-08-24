from torch import nn
import numpy as np
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from torcheval.metrics.functional import (
    binary_precision,
    binary_recall,
    binary_f1_score,
    binary_accuracy,
)
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import os
from dataset import PatientSet
from config import *
import json 
from AttentionUnits import Attention
import scipy


# Set device to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def choose_thresh_roc(professional_diagnose, predicted_diagnose, folder=Path("./test"), sign=""):
    # Convert to CPU only once for plotting and metrics
    professional_diagnose = professional_diagnose.cpu().numpy()
    predicted_diagnose = predicted_diagnose.cpu().numpy()
    
    plt.figure()
    plt.scatter(predicted_diagnose, professional_diagnose)
    plt.xlabel("our score")
    plt.ylabel("professional diagnose")
    plt.savefig(folder / f"{sign}_dist.png")

    lr_fpr, lr_tpr, thresholds = roc_curve(professional_diagnose, predicted_diagnose)
    distances = np.sqrt((lr_fpr - 0) ** 2 + (lr_tpr - 1) ** 2)
    optimal_idx = np.argmin(distances)
    optimal_threshold = thresholds[optimal_idx]

    # Plot ROC curve with optimal threshold
    plt.figure()
    plt.plot(lr_fpr, lr_tpr, marker=".", label=f"ROC Curve (AUC = {roc_auc_score(professional_diagnose, predicted_diagnose):.2f})")
    plt.scatter(lr_fpr[optimal_idx], lr_tpr[optimal_idx], color="red", label=f"Optimal Threshold = {optimal_threshold:.2f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    
    plt.savefig(folder / f"{sign}_roc.png")

    return optimal_threshold

def evaluate(classes, labels):
    labels = labels.int()    
    classes = classes.int() #:TODO make sure we are having already 0.0 or 1.0 floats here 

    n_classes = torch.logical_not(classes)
    n_labels = torch.logical_not(labels)
    
    matrix = confusion_matrix(classes.cpu(), labels.cpu())
    matrix_normalized = matrix / len(labels)

    return {
        "val_accuracy": float(binary_accuracy(classes, labels)),
        "val_precision": float(binary_precision(classes, labels)),
        "val_pos_recall": float(binary_recall(classes, labels)),
        "val_neg_recall": float(binary_recall(n_classes, n_labels)),
        "val_f1": float(binary_f1_score(classes, labels)),
        "confusion_matrix": matrix.tolist(), 
        "confusion_matrix_normalized": matrix_normalized.tolist()
    }

class PatchClassifier(nn.Module):

    def __init__(self, weights=None):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=5, padding=2),
            nn.MaxPool2d(8, stride=8),
            nn.Conv2d(4, 8, kernel_size=5, padding=2),
            nn.MaxPool2d(8, stride=8),
            nn.Flatten(),
            nn.Linear(8 * 4 * 4, 10),
            nn.ReLU(),
            nn.Linear(10, 1),
            nn.Sigmoid(),
        ).to(device)

        self.weight_decay = 0.00
        self.threshold = nn.Parameter(torch.tensor([0.5], device=device))

        if weights:
            self.load_state_dict(torch.load(weights, map_location=device)["model_state_dict"])

        self.loss_fn = nn.BCELoss()
        
        self.patient_dict = {}

    def forward(self, batch):
        return self.layers(batch.to(device, non_blocking=True))

    def movetogpu(self,device):
        self.layers = self.layers.to(device)

    def set_threshold(self, patch_set: DataLoader, save_folder=Path("./test")):
        # Use no_grad for inference
        with torch.no_grad():
            classifier_outputs, labels = self.classify(patch_set, use_threshold=False)
        
        # Convert to CPU once for plotting
        classifier_outputs_np = classifier_outputs.cpu().numpy()
        labels_np = labels.cpu().numpy()
        plt.figure()
        plt.scatter(classifier_outputs_np, labels_np)
        plt.savefig(save_folder / "confusion.png")

        self.threshold = nn.Parameter(
            torch.tensor([choose_thresh_roc(labels, classifier_outputs, save_folder)], device=device)
        )

    def classify(self, dataloader, use_threshold=True):
        classifications = []
        labels = []

        # Use no_grad to disable gradients for inference
        with torch.no_grad():
            for images, lab in dataloader:
                images, lab = images.to(device, non_blocking=True), lab.to(device, non_blocking=True)
                output = self.layers(images)
                
                if use_threshold:
                    classifications.append((output > self.threshold).float())
                else:
                    classifications.append(output)

                labels.append(lab)

        return torch.cat(classifications).squeeze(), torch.cat(labels).squeeze()
    
    def get_patch_scores(self, patient_set):
        
        # Calculate scores with classifier for all patches in Cropped Set
        
        batch_size = 1000
        
        for idx, patient in enumerate(patient_set.patients):
            
            if "classifications" in patient: continue

            _, images = patient_set[idx]
        
            #for im in torch.split(images, split_size_or_sections=batch_size):
            #im = im.to(device, non_blocking=True)
            
            patient["classifications"] = self(images)[:,0].tolist()


class Diagnoser(nn.Module):

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier
    
    def eval(self, patient_set):
        
        self.preload(patient_set)
        
        diagnoses = [self.diagnose(p) for p in  patient_set.patients]
        labels = [p["label"] for p in patient_set.patients]
        
        diagnoses = torch.Tensor(diagnoses)
        labels = torch.Tensor(labels)
        
        return evaluate(diagnoses, labels)
    
    def set_threshold(self, patient_set, folder=(None,None)):
        diagnoses = []
        labels = []
        
        self.preload(patient_set)

        # Use no_grad for inference
        with torch.no_grad():
            for patient in patient_set.patients:
                patient["diagnosis_score"] = self.diagnosis_score(patient)
                diagnoses.append(patient["diagnosis_score"].item())
                labels.append(patient["label"])

        # Convert lists to tensors for threshold calculation
        diagnoses = torch.tensor(diagnoses, device=device)
        labels = torch.tensor(labels, device=device)
        self.threshold = choose_thresh_roc(labels, diagnoses, folder[0], folder[1])
    
    def diagnose(self, patient):

        return self.diagnosis_score(patient) > self.threshold

class TwoThreshDiagnoser(Diagnoser):

    def __init__(self, classifier):
        super().__init__(classifier)
        
    def preload(self, patient_set):
        self.classifier.get_patch_scores(patient_set)
        
    def diagnosis_score(self, patient):
        
        # Count number of positively classified patients
        
        classes = torch.Tensor(patient["classifications"]).to("cuda")
        threshold = self.classifier.threshold.to("cuda")
        
        return (classes > threshold).sum().div(len(classes))


class OneThreshDiagnoser(Diagnoser):

    def __init__(self, classifier):
        super().__init__(classifier)
        
    def preload(self, patient_set):
        self.classifier.get_patch_scores(patient_set)
        
    def diagnosis_score(self, patient):
        
        return torch.Tensor(patient["classifications"]).mean()
    
class DistributionDiagnoser(Diagnoser):
    
    max_moment = 15

    
    def __init__(self, classifier):
        super().__init__(classifier)
        
        self.layers = nn.Sequential(
            nn.Linear(self.max_moment - 1, 1),
            nn.Sigmoid()
        ).to(device)
        
        self.loss_fn = nn.BCELoss()
    
    def train(self, patient_set):
        
        self.preload(patient_set)
        
        epochs = 40
        optimizer = torch.optim.Adam(self.layers.parameters(), lr=0.01)
        
        labels, moments = [], []
        for patient in patient_set.patients:
            labels.append(patient["label"])
            moments.append(patient["moments"])
            
        labels = torch.Tensor(labels).to(device)
        moments = torch.Tensor(moments).to(device)    
            
        for e in range(epochs):
            
            optimizer.zero_grad()
            
            output = self.layers(moments).squeeze(1)

            loss = self.loss_fn(output, labels)
            
            print("Epoch", e, "Loss:", loss)
            loss.backward(retain_graph=True)
            optimizer.step()
        
    def preload(self, patient_set):
        
        self.classifier.get_patch_scores(patient_set)
        
        for patient in patient_set.patients:
            
            moments = [np.mean(patient["classifications"])]
        
            for m in range(2, self.max_moment):
            
                moments.append(scipy.stats.moment(patient["classifications"], order=m))
        
            patient["moments"] = moments
        
    def diagnosis_score(self, patient):
        
        return self.layers(torch.Tensor(patient["moments"]).to(device))
    

class AttentionDiagnoser(Diagnoser):
    
    def __init__(self, classifier):
        super().__init__(classifier)
        
        classifier.base = classifier.layers[:-2]
        self.attention = nn.Sequential(
            Attention({"in_features":10, "decom_space":8, "ATTENTION_BRANCHES":1}),
            nn.Linear(10, 1),
            nn.Sigmoid()
        ).to(device)
        
        self.loss_fn = nn.BCELoss()
        
    def train(self, patient_set):
        
        self.base_classification(patient_set)
        
        epochs = 40
        optimizer = torch.optim.Adam(self.attention.parameters(), lr=0.01)
        
        for e in range(epochs):
            
            optimizer.zero_grad()
            
            total_loss = 0
            
            for patient in patient_set.patients:
        
                output = self.attention(patient["base_classification"].to(device)).squeeze(0)
                
                label = torch.Tensor([patient["label"]]).to(device)
                
                loss = self.loss_fn(output, label)
                
                total_loss += loss
            
            print(total_loss / len(patient_set))
            total_loss.backward(retain_graph=True)
            optimizer.step()
 
    def diagnosis_score(self, patient):
        
        if "base_classification" in patient:
            return self.attention(patient["base_classification"].to(device)).detach().cpu()
        
        else: "Not implemented"
        
    def preload(self, patient_set):
        self.base_classification(patient_set)
    
    def base_classification(self, patient_set):
        
        for idx, patient in enumerate(patient_set.patients):
        
            if "base_classification" not in patient:
                print("Evaluating classifier base on patient", patient["patient_id"])
                base_classification = self.classifier.base(patient_set[idx][1]).detach()
                patient["base_classification"] = base_classification.cpu()
                del base_classification
    
    def set_threshold(self, patient_set, folder=(None,None)):
        diagnoses = []
        labels = []
        
        self.base_classification(patient_set)

        # Use no_grad for inference
        with torch.no_grad():
            for patient in patient_set.patients:
                patient["diagnosis_score"] = self.diagnosis_score(patient)
                diagnoses.append(patient["diagnosis_score"].item())
                labels.append(patient["label"])

        # Convert lists to tensors for threshold calculation
        diagnoses = torch.tensor(diagnoses, device=device)
        labels = torch.tensor(labels, device=device)
        self.threshold = choose_thresh_roc(labels, diagnoses, folder[0], folder[1])