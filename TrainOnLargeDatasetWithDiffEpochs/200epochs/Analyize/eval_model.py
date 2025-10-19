import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

#Imports from your main file
from torchvision import transforms as T
from sklearn.datasets import fetch_lfw_people
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from model import FaceCNN  # Replace with actual file name

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # run on GPU if available

#Load the data again
lfw_people = fetch_lfw_people(min_faces_per_person=0, resize=1.0)  # load full LFW; keep original resolution
images = lfw_people.images                      # numpy array: (N, H, W), grayscale
labels = lfw_people.target                      # original integer labels
target_names = lfw_people.target_names          # list of names indexed by original label ids

# Keep the 100 most frequent identities to match model head (num_classes=100)
label_counts = Counter(labels)                  # count samples per original label
top_100_labels = [lbl for lbl, _ in label_counts.most_common(100)]  # top-100 label ids by frequency

# Filter dataset to only those identities (keeps indices where label ∈ top_100_labels)
filtered_indices = [i for i, lbl in enumerate(labels) if lbl in top_100_labels]
filtered_images = images[filtered_indices]
filtered_labels = labels[filtered_indices]

# Map sparse/original label ids -> compact range [0..99] in the order of top_100_labels
label_mapping = {old: new for new, old in enumerate(top_100_labels)}
filtered_labels = np.array([label_mapping[lbl] for lbl in filtered_labels])

# We only need the test split here; the train split is discarded in this file
_, test_indices = train_test_split(
    np.arange(len(filtered_images)),
    test_size=0.2,
    stratify=filtered_labels,   # preserve class proportions in the split
    random_state=42
)

test_images = filtered_images[test_indices]   # (n_test, H, W)
test_labels = filtered_labels[test_indices]   # (n_test,)

#Dataset Definition
class AugmentedDataset(Dataset):
    """Minimal dataset wrapper that applies transforms and returns tensors on the chosen device."""
    def __init__(self, images, labels, transform=None):
        self.images = images                  # numpy array (N, H, W)
        self.labels = labels                  # numpy array (N,)
        self.transform = transform            # torchvision transforms pipeline

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Convert float image to uint8 for PIL ops (robust for ToTensor/Grayscale)
        img = (self.images[idx] * 255).astype(np.uint8)     # scale to [0..255]
        img = Image.fromarray(img)                          # PIL Image (mode 'L' expected)
        if self.transform:
            img = self.transform(img)                       # CxHxW tensor in float32
        # Move both image and label to device here for convenience
        return img.to(device), torch.tensor(self.labels[idx], dtype=torch.long).to(device)

# Deterministic preprocessing for test (no augmentation)
test_transform = T.Compose([
    T.Grayscale(1),                    # ensure 1 channel
    T.Resize((128, 128)),              # match model input size
    T.ToTensor(),                      # convert to tensor in [0,1]
    T.Normalize([0.5], [0.5])          # normalize to roughly [-1,1]
])

test_dataset = AugmentedDataset(test_images.astype(np.float32), test_labels, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)  # no shuffle for evaluation

#Load the model
model = FaceCNN(num_classes=100).to(device)                      # architecture must match training config
model.load_state_dict(torch.load("best_model.pth", map_location=device))  # load saved weights
model.eval()                                                      # inference mode (no dropout / BN updates)

#Collect predictions
all_preds = []      # predicted class indices
all_targets = []    # ground-truth class indices

with torch.no_grad():                             # disable grad computation for speed/memory
    for images, labels in test_loader:
        outputs = model(images)                   # logits: (B, 100)
        _, predicted = torch.max(outputs, 1)      # argmax over classes -> predicted labels
        all_preds.extend(predicted.cpu().numpy()) # store on CPU as numpy arrays
        all_targets.extend(labels.cpu().numpy())

#Metrics
acc = accuracy_score(all_targets, all_preds)      # overall accuracy
print(f"\n Accuracy: {acc * 100:.2f}%\n")

# Create human-readable class names in the SAME order as the compact labels [0..99]
# top_100_labels contains original ids in frequency order; map to names for the report
report = classification_report(
    all_targets,
    all_preds,
    target_names=[target_names[i] for i in top_100_labels],  # class index k -> original id top_100_labels[k] -> name
    zero_division=0                                          # avoid warnings when a class has no predicted samples
)
print(" Classification Report:")
print(report)

# Confusion matrix (rows = true, cols = predicted)
cm = confusion_matrix(all_targets, all_preds)

plt.figure(figsize=(20, 18))
class_names = [target_names[i] for i in top_100_labels]      # labels for axes consistent with compact indices

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
    cbar_kws={'label': 'Count'}, linewidths=0.5, linecolor='gray'
)

plt.title("Confusion Matrix (Exact Counts)", fontsize=16)
plt.xlabel("Predicted", fontsize=14)
plt.ylabel("True", fontsize=14)
plt.xticks(rotation=90, fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("confusion_matrix_annotated.png", dpi=300)  # persist figure for reports
plt.show()