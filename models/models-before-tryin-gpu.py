from torch import nn
from pathlib import Path
import torch
from sklearn.metrics import roc_curve, roc_auc_score
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torcheval.metrics.functional import (
    binary_precision,
    binary_recall,
    binary_f1_score,
    binary_accuracy,
)
from sklearn.metrics import confusion_matrix

gpu = torch.device("cuda")

def choose_thresh_roc(professional_diagnose, predicted_diagnose, folder=Path("./test_")):

    lr_fpr, lr_tpr, thresholds = roc_curve(professional_diagnose, predicted_diagnose)

    # Calculate the distance from each point to the top-left corner (0,1)
    distances = np.sqrt((lr_fpr - 0) ** 2 + (lr_tpr - 1) ** 2)

    # Find the threshold that gives the minimum distance
    optimal_idx = np.argmin(distances)
    
    auc_score = roc_auc_score(professional_diagnose, predicted_diagnose)
    optimal_threshold = thresholds[optimal_idx]
    
    plt.clf()
    # Plot the ROC curve
    plt.plot(lr_fpr, lr_tpr, marker=".", label="ROC Curve (AUC = {:.2f})".format(auc_score))
    plt.scatter(
    lr_fpr[optimal_idx],
    lr_tpr[optimal_idx],
    color="red",
    label=f"Optimal Threshold = {optimal_threshold}"
    )
    
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    # show the legend
    plt.legend()
    # show the plot
    plt.savefig(str(folder) +  "roc.png")
    
    return optimal_threshold

def evaluate(classes, labels):
    
    # accuracy = 1 - torch.sum(torch.bitwise_xor(classes, labels)) / len(
    # labels
    # )
    
    labels = labels >= 1

    n_classes = torch.logical_not(classes)
    n_labels = torch.logical_not(labels)
    
    # pos_recall = torch.sum(torch.bitwise_and(classes, labels)) / torch.sum(labels)
    # neg_recall = torch.sum(torch.bitwise_and(n_classes, n_labels)) / torch.sum(n_labels)
    
    return {
        "val_accuracy": float(binary_accuracy(classes, labels)),
        "val_precision": float(binary_precision(classes, labels)),
        "val_pos_recall": float(binary_recall(classes, labels)),
        "val_neg_recall": float(binary_recall(n_classes, n_labels)),
        "val_f1": float(binary_f1_score(classes, labels)),
        "confusion_matrix": confusion_matrix(classes, labels).tolist()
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
        )
        
        self.weight_decay = 0.00
        
        self.threshold = nn.Parameter(None)
   
        self.to(gpu)
     
        if weights:
            self.load_state_dict(torch.load(weights))

        self.loss_fn = nn.BCELoss()

    def forward(self, batch):

        return self.layers(batch)

    def set_threshold(self, patch_set: DataLoader, save_folder=Path("./test")):
        
        classifier_output, labels =   self.classify(patch_set, use_threshold=False)
        
        classifier_output = classifier_output.detach().numpy()
        labels = labels.detach().numpy()
    
        plt.clf()
        plt.scatter(classifier_output, labels)
        plt.savefig(str(save_folder) + "_confusion.png")

        threshold = choose_thresh_roc(labels, classifier_output, save_folder)

        self.threshold = nn.Parameter(torch.Tensor([threshold]))

    def classify(self, dataloader, use_threshold=True):

        classifications = []
        labels = []

        for images, lab in dataloader:
            
            if use_threshold:
                classifications.append(self.layers(images) > float(self.threshold))
            else: 
                classifications.append(self.layers(images))
            
            labels.append(lab)

        return torch.squeeze(torch.concat(classifications)), torch.squeeze(torch.concat(labels))
    
        # patch_set.shuffle = False

        # model_output = torch.concat([(self.layers(img)) for img, _ in patch_set]).detach().numpy()
        # labels = patch_set.dataset.labels


class Diagnoser(nn.Module):

    def __init__(self, classifier):
        super().__init__()

        self.classifier = classifier


class TwoThreshDiagnoser(Diagnoser):

    def __init__(self, *args):
        super().__init__(*args)

    def set_threshold(self, patient_set):
        
        for patient, images in patient_set:

            patient["classifications"]  = self.classifier(images)
            
            patient["diagnosis_score"] = torch.mean(patient["classifications"])
        
        diagnoses = [p["diagnosis_score"].detach().numpy() for p in patient_set.patients]
        labels = [p["label"] for p in patient_set.patients]

        self.threshold = choose_thresh_roc(labels, diagnoses)

    def classify(self, patient):

        return torch.mean(self.classifier.classify(patient["images"])) > self.threshold


class OneThreshDiagnoser(nn.Module):

    def __init__(self, *args):
        super().__init__(*args)

    def set_threshold(self, patient_set):
        
        for patient, images in patient_set:

            patient["classifications"]  = self.classifier(images)
            
            patient["diagnosis_score"] = torch.mean(patient["classification_score"])
        
        diagnoses = [p["diagnosis_score"] for p in patient_set.patients]
        labels = [p["label"] for p in patient_set.patients]

        self.threshold = choose_thresh_roc(labels, diagnoses)

    def classify(self, patient):

        return torch.mean(self.classifier(patient["images"])) > self.threshold
