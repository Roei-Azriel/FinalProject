import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
import json
from face_rec import FaceCNN   # import your CNN architecture

# Choose device: GPU if available, otherwise CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model + class names
num_classes = 5
model = FaceCNN(num_classes=num_classes).to(device)  # instantiate model with correct head size
model.load_state_dict(torch.load("models/final_model_5_people.pth", map_location=device))  # load trained weights
model.eval()  # evaluation mode: disables dropout and uses BN running stats

# Load index→class-name mapping saved during training
with open("models/class_names_5_people.json", "r") as f:
    idx_to_class = json.load(f)  # e.g., {"0": "Alice", "1": "Bob", ...}

# Preprocessing pipeline
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # ensure 1 channel (model expects grayscale)
    transforms.Resize((128, 128)),                # match training input size
    transforms.ToTensor(),                        # convert PIL to tensor [0,1]
    transforms.Normalize([0.5], [0.5])            # normalize to roughly [-1,1]
])

# Open webcam (index 0 = default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" We were unable to open the camera.")
    exit()

print("Camera opened — Live Detection active. Press Q to exit.")

# Main inference loop
while True:
    ret, frame = cap.read()  # frame is BGR (OpenCV default)
    if not ret:
        break

    # Convert OpenCV BGR frame -> RGB -> PIL image for torchvision transforms
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # Apply same preprocessing used in training; add batch dimension
    input_tensor = transform(pil_img).unsqueeze(0).to(device)  # shape: (1, 1, 128, 128)

    # Forward pass (no gradients needed during inference)
    with torch.no_grad():
        outputs = model(input_tensor)                 # logits, shape: (1, num_classes)
        probabilities = torch.softmax(outputs, dim=1) # convert logits -> probabilities
        max_prob, predicted = torch.max(probabilities, 1)  # best class and its prob

        # Confidence threshold: below this, label as Unknown
        if max_prob.item() < 0.6:
            label = "Unknown"
        else:
            # idx_to_class keys are strings; predicted.item() returns int
            label = idx_to_class[str(predicted.item())]

    # Draw label on the original (BGR) frame
    cv2.putText(frame, label, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    # Show live window
    cv2.imshow('Live Face Recognition', frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up camera and windows
cap.release()
cv2.destroyAllWindows()
