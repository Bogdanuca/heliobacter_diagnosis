from config import *
from sklearn.metrics import roc_curve, roc_auc_score
from dataset import *
from torch.utils.data import DataLoader
import datetime
import numpy as np
import torch
import wandb
import json
from models.models import PatchClassifier, evaluate

# Set device to GPU if available
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# learning_rate = 0.01

# # Initialize Models with weights and move to device
# classifier = PatchClassifier().to(device)
# optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate, weight_decay=classifier.weight_decay)

# # Create DataLoader for annotated patches with respective labels
# batch_size = 700
# patch_datasplits = init_k_fold_set(mode="Patches")
# patient_datasplits = init_k_fold_set(mode="Patients")
# # train_set, val_set = init_patchtrain_set()
# # train_dataloader = DataLoader(train_set, batch_size, shuffle=True)
# # val_dataloader = DataLoader(val_set, batch_size, shuffle=True)

# # WandB login
# wandb.login(key=WANDB_API)

# run = wandb.init(
#     project="heliobacter-diagnosis",
#     config={
#         "dataset": train_set.callsign,
#         "train_points": len(train_set),
#         "val_points": len(val_set),
#         "train_distribution": train_set.distribution,
#         "val_distribution": val_set.distribution,
#         "weight_decay": classifier.weight_decay,
#         "batch_size": batch_size,
#         "learning_rate": learning_rate
#     },
# )

# model_storage = model_path / "shawoll"
# epochs = 200

# EarlyStopping Class Definition
class EarlyStopping:
    def __init__(self, patience=25, min_delta=0.1, checkpoint_path="checkpoint.pt", warmup=25):
        """
        Initialize the early stopping mechanism.

        Args:
            patience (int): How many epochs to wait after last improvement before stopping.
            min_delta (float): Minimum change to be considered an improvement.
            checkpoint_path (str): Path to save the best model checkpoint.
            warmup (int): Minimum number of epochs to wait before early stopping can start checking.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.checkpoint_path = checkpoint_path
        self.warmup = warmup
        self.epoch = 0  # Track current epoch

    def __call__(self, val_loss, model):
        self.epoch += 1  # Update epoch count

        # Only start early stopping check after warmup period
        if self.epoch <= self.warmup:
            print(f"Warmup period (epoch {self.epoch}/{self.warmup}): Early stopping not checking yet.")
            return  # Exit without checking for improvement

        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            # Save checkpoint
            torch.save(model.state_dict(), self.checkpoint_path)
            print(f"Validation loss improved. Model saved to {self.checkpoint_path}.")
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                print("Early stopping triggered.")

def generate_unique_id():
    # Get the current date and time (down to microseconds)
    current_time = datetime.datetime.now()

    # Format the date and time as a string
    unique_id = current_time.strftime('%Y%m%d_%H%M%S_%f')

    return unique_id


def run(device):
    ### config here
    learning_rate = 0.01
    # WandB login
    wandb.login(key=WANDB_API)
    unique_name = generate_unique_id()

    model_storage = model_path/"shawoll"/unique_name
    model_storage.mkdir(parents=True, exist_ok=True)
    epochs = 500
    batch_size = 1500
    # Create DataLoader for annotated patches with respective labels
    patch_datasplits = init_k_fold_set(mode="Patches")
    # patient_datasplits = init_k_fold_set(mode="Patients")



    for run_id in range(len(patch_datasplits)):
        # Initialize Models with weights and move to device
        classifier = PatchClassifier()

        # classifier.movetogpu(device)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate, weight_decay=classifier.weight_decay)


        train_set = patch_datasplits[run_id][0]
        val_set = patch_datasplits[run_id][1]
        train_dataloader = DataLoader(train_set, batch_size, shuffle=True)
        val_dataloader = DataLoader(val_set, batch_size, shuffle=True)
        run = wandb.init(
            project="heliobacter-diagnosis",
            config={
                "dataset": train_set.callsign,
                "train_points": len(train_set),
                "val_points": len(val_set),
                "train_distribution": train_set.distribution,
                "val_distribution": val_set.distribution,
                "weight_decay": classifier.weight_decay,
                "batch_size": batch_size,
                "learning_rate": learning_rate,

            },
        )
        run.name = f"{unique_name}_{run_id}"
        checkpoint_path = model_storage / f"{run.name}_best.pt"
        early_stopping = EarlyStopping(patience=50, min_delta=0.01, checkpoint_path=checkpoint_path, warmup=30)


        for e in range(epochs):
            # Training phase
            classifier.train()  # Set model to training mode
            loss_tracker = []

            for images, labels in train_dataloader:
                # Transfer images and labels to the GPU
                # images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

                # Zero gradients for every batch
                optimizer.zero_grad()
                # Forward pass
                outputs = classifier(images)
                # Compute loss and backpropagate
                loss = classifier.loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

                # Track loss
                loss_tracker.append(loss.item())

            train_loss = np.mean(loss_tracker)

            # Validation phase
            classifier.eval()  # Set model to evaluation mode
            with torch.no_grad():
                val_outputs, val_labels = classifier.classify(val_dataloader, use_threshold=False)
                val_labels = val_labels.to(device)
                val_loss = classifier.loss_fn(val_outputs, val_labels)

            # Log and print losses
            log = {
                "train_loss": float(train_loss),
                "val_loss": float(val_loss.item()),
            }
            wandb.log(log)
            print(f"Epoch [{e+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            # Check for early stopping
            early_stopping(val_loss.item(), classifier)

            # Stop training if early stopping criterion is met
            if early_stopping.early_stop:
                print("Stopping training early due to early stopping.")
                break



        # Ensure directory for saving evaluation outputs exists
        save_folder = model_storage / run.name
        save_folder.mkdir(parents=True, exist_ok=True)

        # Load the best model checkpoint for final evaluation
        classifier.load_state_dict(torch.load(checkpoint_path))

        # Determine ideal threshold on the train  set
        classifier.set_threshold(train_dataloader, model_storage / run.name)

        # Final evaluation
        val_class, val_labels = classifier.classify(val_dataloader)
        val_class, val_labels = val_class.to(device), val_labels.to(device)
        evaluation = evaluate(val_class, val_labels)

        # Log final results and save them
        log["run_settings"] = dict(run.config.items())
        log["evaluation"] = evaluation
        wandb.log(evaluation)

        with open(save_folder / f"{run.name}.log", "w") as f:
            json.dump(log, f)

        # Save the final model
        torch.save({"model_state_dict": classifier.state_dict(),
                    "evaluation": evaluation},
                save_folder / f"{run.name}.pt")
        run.finish()


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    print(f'training device: {device}')
    run(device)