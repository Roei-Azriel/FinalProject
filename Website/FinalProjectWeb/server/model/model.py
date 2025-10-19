import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
import os
import random
import json
import matplotlib.pyplot as plt
import cv2
from PIL import ImageFile
import sys

ImageFile.LOAD_TRUNCATED_IMAGES = True  # allow loading truncated JPEGs instead of failing

# Select device (GPU if available; otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Model definition
class FaceCNN(nn.Module):
    def __init__(self, num_classes=100):
        super(FaceCNN, self).__init__()
        # Block 1: 1 -> 64 channels, downsample by 2
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, padding=1),  # keep H,W
            nn.BatchNorm2d(64),                                                   # per-channel BN
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)                                 # H/2, W/2
        )
        # Block 2: 64 -> 128 channels, downsample
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Block 3: 128 -> 256 channels, downsample
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Block 4: 256 -> 512 channels, downsample
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.gap = nn.AdaptiveAvgPool2d((1,1))  # global average pool to (C,1,1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),                 # regularization
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)        # logits for N classes
        )

    def forward(self, x):
        x = self.block1(x)     # (N, 64, H/2,  W/2)
        x = self.block2(x)     # (N,128, H/4,  W/4)
        x = self.block3(x)     # (N,256, H/8,  W/8)
        x = self.block4(x)     # (N,512, H/16, W/16)
        x = self.gap(x)        # (N,512,1,1)
        x = x.view(x.size(0), -1)  # flatten -> (N,512)
        x = self.classifier(x)     # (N,num_classes)
        return x

# Eval helper: return accuracy (%)
def evaluate_model(model, data_loader):
    model.eval()                              # inference mode (BN uses running stats, dropout off)
    correct, total = 0, 0
    with torch.no_grad():                     # no grad for speed/memory
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)           # logits
            _, predicted = torch.max(outputs, 1)  # argmax class indices
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

# Fine-tuning entrypoint
def fine_tune_model(training_data):
    # On-the-fly preprocessing & light augmentation
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),   # ensure 1 channel
        transforms.Resize((128, 128)),                 # match model input
        transforms.RandomHorizontalFlip(),             # augment
        transforms.RandomRotation(15),                 # small rotations
        transforms.ToTensor(),                         # [0,1] tensor
        transforms.Normalize([0.5], [0.5])            # (x-0.5)/0.5 -> roughly [-1,1]
    ])

    # Expect folder structure: training_data/<class_name>/*.jpg
    dataset = datasets.ImageFolder(root=training_data, transform=transform)

    # Automatically set the number of classes from subfolder count
    num_classes = len(dataset.classes)  # ← auto-detected from directory names

    # Split into train/test subsets (80/20)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

    # Create model with correct head size and move to device
    model = FaceCNN(num_classes=num_classes).to(device)

    # Freeze all layers, then unfreeze last conv block + classifier for fine-tuning
    for param in model.parameters():
        param.requires_grad = False
    for param in model.block4.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Loss & optimizer only over trainable params
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

    best_acc = 0
    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()                         # training mode
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()             # clear grads
            outputs = model(images)           # forward
            loss = criterion(outputs, labels) # CE loss
            loss.backward()                   # backprop
            optimizer.step()                  # update weights

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        # Epoch metrics
        train_accuracy = 100.0 * correct / total
        test_accuracy = evaluate_model(model, test_loader)
        avg_loss = running_loss / len(train_loader)

        # Save best weights to disk for backend to serve (download endpoint)
        if best_acc < test_accuracy:
            best_acc = test_accuracy
            torch.save(model.state_dict(), "custom_weights.pth")

        print(
            f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, "
            f"Train Accuracy: {train_accuracy:.2f}%, Test Accuracy: {test_accuracy:.2f}%"
        )
    
    # Print a compact JSON summary (stdout is captured by your Node server)
    summary = {
        "best_test_accuracy": best_acc,
        "epochs": num_epochs
    }
    print(json.dumps(summary))

# CLI entry
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python model.py <training_data_path>")
        sys.exit(1)

    training_data = sys.argv[1]            # e.g., "./training_data"
    fine_tune_model(training_data)
