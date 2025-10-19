import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
import random
import matplotlib.pyplot as plt
import cv2
from PIL import ImageFile
import json

ImageFile.LOAD_TRUNCATED_IMAGES = True

class FaceCNN(nn.Module):
    def __init__(self, num_classes=100):
        super(FaceCNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.gap = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = FaceCNN(num_classes=100).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))


num_classes_new = 5
model.classifier[-1] = nn.Linear(256, num_classes_new).to(device)


for param in model.parameters():
    param.requires_grad = False
for param in model.block4.parameters():
    param.requires_grad = True
for param in model.classifier.parameters():
    param.requires_grad = True

base_dir = os.path.dirname(__file__)
train_dir = os.path.join(base_dir, "gmar_project_image", "train")
test_dir  = os.path.join(base_dir, "gmar_project_image", "test")

def get_random_image_from_each_folder(base_dir):
    images = {}
    people = [p for p in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, p))]
    for person in people:
        person_path = os.path.join(base_dir, person)
        person_images = [img for img in os.listdir(person_path) if img.lower().endswith(('png', 'jpg', 'jpeg'))]
        if person_images:
            random_image = random.choice(person_images)
            images[person] = os.path.join(person_path, random_image)
    return images

def display_images(images_dict, title):
    num_images = len(images_dict)
    if num_images == 0:
        print(f"No images found for{title}")
        return
    fig, axes = plt.subplots(1, num_images, figsize=(15, 5))
    fig.suptitle(title, fontsize=16)
    if num_images == 1:
        axes = [axes]
    for ax, (person, image_path) in zip(axes, images_dict.items()):
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(person)
        ax.axis("off")
    plt.show()

train_images = get_random_image_from_each_folder(train_dir)
test_images = get_random_image_from_each_folder(test_dir)
display_images(train_images, "Random Image from Each Person - Train Set")
display_images(test_images, "Random Image from Each Person - Test Set")


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset  = datasets.ImageFolder(root=test_dir, transform=transform)

print("Class mapping:", train_dataset.class_to_idx)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=2, shuffle=False)

def evaluate_model(model, data_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

if __name__ == "__main__":
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

    num_epochs = 80
    train_acc_list = []
    test_acc_list = []
    loss_list = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_accuracy = 100.0 * correct / total
        test_accuracy = evaluate_model(model, test_loader)
        avg_loss = running_loss / len(train_loader)

        train_acc_list.append(train_accuracy)
        test_acc_list.append(test_accuracy)
        loss_list.append(avg_loss)

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%, Test Accuracy: {test_accuracy:.2f}%")

    # שמירה
    save_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "final_model_5_people.pth")
    torch.save(model.state_dict(), model_path)

    class_to_idx = train_dataset.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    json_path = os.path.join(save_dir, "class_names_5_people.json")
    with open(json_path, "w") as f:
        json.dump(idx_to_class, f)

    print("The model and classes were saved successfully.")

    def plot_confusion_matrix_and_report(model, dataloader, class_names):
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.show()

        print("Classification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names))

    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    plot_confusion_matrix_and_report(model, test_loader, class_names)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs + 1), loss_list, label="Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Over Epochs")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs + 1), train_acc_list, label="Train Acc")
    plt.plot(range(1, num_epochs + 1), test_acc_list, label="Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Over Epochs")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()