from config import *
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score

tp = 0   # true positive 
fp = 0   # false negative
tn = 0
fn = 0 

professional_diagnose = []
predicted_diagnose = [] 
predicted_score = []



# This file is just to analyse diagnosis score, calculate ROC to gte the best threshold. You need to specify diagnosis output file before running this script

with open(diagnosis_file, 'r') as file:
    lines = file.readlines()

for line in lines:
    line = line.strip().split()
    professional_diagnose.append(int(line[-2]))
    predicted_diagnose.append(int(line[-3]))
    predicted_score.append(float(line[-4]))

    if line[-2] == '1' and line[-3] == '1':
        line.append("True-positive") 
        tp += 1

    if line[-2] == '0' and line[-3] == '0':
        line.append("True-negative") 
        tn += 1

    if line[-2] == '1' and line[-3] == '0':
        line.append("False-negative") 
        fn += 1

    if line[-2] == '0' and line[-3] == '1':
        line.append("False-positive") 
        fp += 1
    
    print(line)

print ("TP: ",tp," TN: ",tn," FP: ",fp," FN: ",fn)

auc_score = roc_auc_score(professional_diagnose,predicted_diagnose)

print("AUC score: ",auc_score)


lr_fpr, lr_tpr, thresholds = roc_curve(professional_diagnose, predicted_score)

# Calculate the distance from each point to the top-left corner (0,1)
distances = np.sqrt((lr_fpr - 0)**2 + (lr_tpr - 1)**2)

# Find the threshold that gives the minimum distance
optimal_idx = np.argmin(distances)
optimal_threshold = thresholds[optimal_idx]

# Plot the ROC curve
plt.plot(lr_fpr, lr_tpr, marker='.', label='ROC Curve (AUC = {:.2f})'.format(auc_score))
plt.scatter(lr_fpr[optimal_idx], lr_tpr[optimal_idx], color='red', label='Optimal Threshold = {:.2f}'.format(optimal_threshold))



plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
# show the legend
plt.legend()
# show the plot
plt.show()