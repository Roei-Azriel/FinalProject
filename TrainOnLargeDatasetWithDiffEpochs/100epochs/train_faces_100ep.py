import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.datasets import fetch_lfw_people
from collections import Counter
from PIL import Image, ImageFile
import numpy as np
import matplotlib.pyplot as plt
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split

ImageFile.LOAD_TRUNCATED_IMAGES = True  # Ensures partially downloaded or truncated images are still loaded instead of raising an error

# Select device: use GPU if available, otherwise fallback to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------
# FaceCNN Model Definition
# -----------------------------
class FaceCNN(nn.Module):
    def __init__(self, num_classes=100):
        super(FaceCNN, self).__init__()

        # Block 1: First convolutional layer group
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),      # Conv layer: input has 1 channel (grayscale), output has 64 feature maps, kernel 3x3, padding keeps spatial size
            nn.BatchNorm2d(64),                  # Batch normalization: normalizes each batch to stabilize learning
            nn.ReLU(inplace=True),               # ReLU activation: introduces non-linearity (inplace saves memory)
            nn.MaxPool2d(2, 2)                   # Max pooling: reduces width and height by factor of 2
        )

        # Block 2: Second convolutional layer group
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),    # Conv: takes 64 feature maps, produces 128
            nn.BatchNorm2d(128),                 # Normalize across 128 channels
            nn.ReLU(inplace=True),               # Non-linear activation
            nn.MaxPool2d(2, 2)                   # Downsample by 2
        )

        # Block 3: Third convolutional layer group
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),   # Conv: from 128 channels to 256
            nn.BatchNorm2d(256),                 # Normalize across 256 channels
            nn.ReLU(inplace=True),               # Activation
            nn.MaxPool2d(2, 2)                   # Downsample by 2
        )

        # Block 4: Fourth convolutional layer group
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),   # Conv: from 256 to 512 channels
            nn.BatchNorm2d(512),                 # Normalize across 512 channels
            nn.ReLU(inplace=True),               # Activation
            nn.MaxPool2d(2, 2)                   # Downsample by 2
        )

        # Global Average Pooling: output shape will be (batch, 512, 1, 1)
        self.gap = nn.AdaptiveAvgPool2d((1,1))   # Averages each feature map to a single value

        # Fully Connected Classifier:
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),                     # Drop 50% of neurons randomly (regularization)
            nn.Linear(512, 256),                 # Fully connected: input size matches GAP output (512), output 256 neurons
            nn.ReLU(inplace=True),               # Activation
            nn.Dropout(0.5),                     # Another dropout for regularization
            nn.Linear(256, num_classes)          # Final output layer: produces logits for `num_classes`
        )

    def forward(self, x):
        # Pass input through all 4 convolutional blocks
        x = self.block1(x)   # Output: (batch, 64, H/2, W/2)
        x = self.block2(x)   # Output: (batch, 128, H/4, W/4)
        x = self.block3(x)   # Output: (batch, 256, H/8, W/8)
        x = self.block4(x)   # Output: (batch, 512, H/16, W/16)

        # Global average pooling reduces spatial dimensions to 1x1
        x = self.gap(x)      # Output: (batch, 512, 1, 1)

        # Flatten for the fully connected layers
        x = x.view(x.size(0), -1)  # Output: (batch, 512)

        # Pass through the classifier (dense layers)
        return self.classifier(x)

# Factory function to create and move the model to the right device
def get_face_cnn(num_classes=100):
    return FaceCNN(num_classes=num_classes).to(device)


# Load the LFW dataset (Labeled Faces in the Wild).
# min_faces_per_person=0 includes ALL identities (even with a single image),
# resize=1.0 keeps original LFW resolution (62x47 grayscale by default when fetched as images).
lfw_people = fetch_lfw_people(min_faces_per_person=0, resize=1.0)
images = lfw_people.images            # numpy array: (n_samples, H, W), grayscale floats in [0, 255] or [0, 1] depending on loader
labels = lfw_people.target            # integer label per image
target_names = lfw_people.target_names# array of class names indexed by original label ids

# Count images per original label (identity) to find the most frequent ones.
label_counts = Counter(labels)
top_100_labels = [lbl for lbl, _ in label_counts.most_common(100)]  # keep the 100 identities with the most samples

# Filter dataset to only those top 100 identities.
filtered_indices = [i for i, lbl in enumerate(labels) if lbl in top_100_labels]
filtered_images = images[filtered_indices]           # restricted image set
filtered_labels = labels[filtered_indices]           # restricted labels (still original ids)

# Remap original labels (which may be sparse ids) to a compact range [0..99].
label_mapping = {old: new for new, old in enumerate(top_100_labels)}
filtered_labels = np.array([label_mapping[lbl] for lbl in filtered_labels])  # new labels 0..99

# Stratified split so class proportions are preserved between train and test.
train_indices, test_indices = train_test_split(
    np.arange(len(filtered_images)),
    test_size=0.2,                 # 80% train / 20% test
    stratify=filtered_labels,      # keep class distribution
    random_state=42                # reproducible split
)
train_images = filtered_images[train_indices]
train_labels = filtered_labels[train_indices]
test_images = filtered_images[test_indices]
test_labels = filtered_labels[test_indices]

# Cache original image spatial size (before any torch transforms/resize).
height, width = train_images.shape[1], train_images.shape[2]

# -----------------------------
# Class balancing via oversampling
# -----------------------------

train_images = train_images.astype(np.float32)             # ensure float32 before reshaping
train_vectors = train_images.reshape(len(train_images), -1) # flatten each image to 1D vector (n_samples, H*W)

# RandomOverSampler duplicates minority-class samples to balance the label distribution.
# Note: oversampling on flattened arrays is fine since we reshape back to images after.
ros = RandomOverSampler()
balanced_train_vectors, balanced_train_labels = ros.fit_resample(train_vectors, train_labels)

# Reshape balanced vectors back to (N, H, W) images for torchvision transforms later.
balanced_train_images = balanced_train_vectors.reshape(-1, height, width)

# -----------------------------
# Torchvision transforms (data augmentation & normalization)
# -----------------------------
import torchvision.transforms as T
train_transform = T.Compose([
    T.Grayscale(1),                               # ensure single channel (some loaders may return L mode already)
    T.Resize((128, 128)),                         # unify size expected by the CNN
    T.RandomHorizontalFlip(),                     # augment symmetry
    T.RandomRotation(20),                         # small rotations
    T.RandomAffine(degrees=15, shear=10, scale=(0.8, 1.2)),  # more diverse geometric augments
    T.ColorJitter(brightness=0.2, contrast=0.2),  # brightness/contrast perturbations
    T.ToTensor(),                                 # convert PIL image -> tensor in [0,1]
    T.Normalize([0.5], [0.5])                     # normalize channel: (x-0.5)/0.5 -> roughly [-1,1]
])
test_transform = T.Compose([
    T.Grayscale(1),
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize([0.5], [0.5])                     # NO augmentation on test; only deterministic preprocessing
])

# Custom Dataset that applies transforms on-the-fly
class AugmentedDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images            # numpy array (N, H, W)
        self.labels = labels            # numpy array (N,)
        self.transform = transform      # torchvision transform pipeline

    def __len__(self):
        return len(self.images)         # number of samples

    def __getitem__(self, idx):
        # Convert float image to uint8 [0..255] for PIL transforms
        img = (self.images[idx] * 255).astype(np.uint8)   # robust for PIL; if already [0..255], multiplying is still ok
        img = Image.fromarray(img)                        # create a PIL Image (mode 'L' expected by Grayscale(1))
        lbl = self.labels[idx]                            # integer class id

        if self.transform:
            img = self.transform(img)                     # apply augmentation / normalization -> returns torch.Tensor CxHxW

        # Move both image and label to the selected device here
        # (alternative: return on CPU and move to device inside the training loop).
        return img.to(device), torch.tensor(lbl, dtype=torch.long).to(device)

# Build train/test datasets and DataLoaders.
train_dataset = AugmentedDataset(balanced_train_images, balanced_train_labels, transform=train_transform)
test_dataset  = AugmentedDataset(test_images.astype(np.float32), test_labels, transform=test_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)   # shuffle for SGD
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)   # no shuffle for evaluation

# Class-weighted loss to mitigate residual imbalance
class_counts = Counter(balanced_train_labels)               # counts AFTER oversampling (should be near-uniform)
total_samples = sum(class_counts.values())
class_weights = torch.tensor(
    [total_samples / class_counts[i] for i in range(len(class_counts))],  # inverse-frequency weights per class id
    dtype=torch.float
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)       # weighted cross-entropy
model = get_face_cnn(num_classes=100)                       # create model with 100 classes
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam optimizer with a standard LR

# Evaluation helper (accuracy %)
def evaluate_model(model, data_loader):
    model.eval()                                            # disable dropout/bn updates
    correct, total = 0, 0
    with torch.no_grad():                                   # no gradients during eval
        for images, labels in data_loader:
            outputs = model(images)                         # forward pass
            _, predicted = torch.max(outputs, 1)            # get class index of max logit
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total                          # percentage accuracy

# Training state containers
train_losses = []       # average loss per epoch (train)
train_accuracies = []   # accuracy % per epoch (train)
test_accuracies = []    # accuracy % per epoch (test)

best_accuracy = 0.0     # tracking best test accuracy
best_epoch = 0          # epoch where best model was found
best_model_path = "best_model.pth"  # where to persist weights

# Main training loop
num_epochs = 100
for epoch in range(num_epochs):
    model.train()                                          # enable dropout/bn for training
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        optimizer.zero_grad()                              # clear previous gradients
        outputs = model(images)                            # forward pass
        loss = criterion(outputs, labels)                  # compute weighted CE loss
        loss.backward()                                    # backprop gradients
        optimizer.step()                                   # update parameters

        running_loss += loss.item()                        # accumulate batch loss
        _, predicted = torch.max(outputs, 1)               # predicted class
        total += labels.size(0)
        correct += (predicted == labels).sum().item()      # count correct predictions

    # End-of-epoch metrics
    train_accuracy = 100.0 * correct / total
    test_accuracy  = evaluate_model(model, test_loader)    # full test pass
    avg_loss       = running_loss / len(train_loader)

    # Save for plotting
    train_losses.append(avg_loss)
    train_accuracies.append(train_accuracy)
    test_accuracies.append(test_accuracy)

    # Checkpoint the best model on test accuracy
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_epoch = epoch + 1
        torch.save(model.state_dict(), best_model_path)    # save only weights for compactness
        print(f"✔ Model saved at epoch {best_epoch}! Best Test Accuracy so far: {best_accuracy:.2f}%")

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, "
          f"Train Accuracy: {train_accuracy:.2f}%, Test Accuracy: {test_accuracy:.2f}%")

print(f"\nBest Model was found at epoch {best_epoch} with Test Accuracy: {best_accuracy:.2f}%")

# Visualization: training curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.title('Loss per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(test_accuracies, label='Test Accuracy')
plt.title('Accuracy per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png")   # save curves to file for later review
plt.show()

# Reload the best weights and verify test accuracy
model_loaded = get_face_cnn(num_classes=100)                                   # fresh model with same head
model_loaded.load_state_dict(torch.load(best_model_path, map_location=device)) # load best weights
model_loaded.eval()
loaded_test_acc = evaluate_model(model_loaded, test_loader)                    # confirm performance
print(f"After re-loading the best model (epoch {best_epoch}), Test Accuracy: {loaded_test_acc:.2f}%")
