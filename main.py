# ✅ Clean Hugging Face ViT-based Deepfake Detector in Colab

# Step 1: Install only required libraries
!pip install -q transformers datasets timm accelerate

# Step 2: Import libraries
import os
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from transformers import ViTForImageClassification, ViTFeatureExtractor
from PIL import Image
from sklearn.model_selection import train_test_split
import numpy as np
from google.colab import drive
drive.mount('/content/drive')

# Step 3: Define Dataset Class
class DeepfakeDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)

# Step 4: Load Data (update this path if needed)
real_dir = "/content/drive/MyDrive/unzipped_folder/Train/Real"
fake_dir = "/content/drive/MyDrive/unzipped_folder/Train/Fake"

real_images = [os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.endswith(('.jpg', '.png'))]
fake_images = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.png'))]

image_paths = real_images + fake_images
labels = [0]*len(real_images) + [1]*len(fake_images)

X_train, X_val, y_train, y_val = train_test_split(image_paths, labels, test_size=0.2, random_state=42)

# Step 5: Load Pretrained ViT Feature Extractor
feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224")
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=feature_extractor.image_mean, std=feature_extractor.image_std)
])

train_dataset = DeepfakeDataset(X_train, y_train, transform)
val_dataset = DeepfakeDataset(X_val, y_val, transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

from transformers import ViTConfig

# Step 6: Load Pretrained ViT Model and Replace Classification Head
config = ViTConfig.from_pretrained("google/vit-base-patch16-224")
config.num_labels = 2  # Binary classification: Real vs Fake

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    config=config,
    ignore_mismatched_sizes=True  # This allows replacing the final layer
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


# Step 7: Training Loop (Quick Demo Training)
from torch.optim import AdamW
from tqdm import tqdm

optimizer = AdamW(model.parameters(), lr=2e-5)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(15):  # change to 5-10 for better accuracy
    model.train()
    total_loss = 0
    for imgs, labels in tqdm(train_loader):
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs).logits
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# Step 8: Evaluation
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs).logits
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

print(f"\n✅ Validation Accuracy: {100 * correct / total:.2f}%")

# Step 9: Predict on a single image (update path accordingly)
def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    outputs = model(img).logits
    probs = torch.nn.functional.softmax(outputs, dim=1)
    pred = torch.argmax(probs).item()
    confidence = probs[0][pred].item()
    label = "Fake" if pred == 1 else "Real"
    print(f"Image: {image_path}\nPrediction: {label} (Confidence: {confidence:.2f})")

# Example:
predict("/content/drive/MyDrive/Deepfake_project/Deepfake_project/data/test/khuu.jpg")
predict("/content/drive/MyDrive/Deepfake_project/Deepfake_project/data/test/test_image1.jpg")

# ✅ Step 10: Evaluate on Unseen Test Dataset (with per-image prediction + total real/fake counts)

# unseen test image folders
unseen_real_dir = "/content/drive/MyDrive/Deepfake_project/Deepfake_project/data/test/real"
unseen_fake_dir = "/content/drive/MyDrive/Deepfake_project/Deepfake_project/data/test/fake"

# Get image paths
unseen_real_images = [os.path.join(unseen_real_dir, f) for f in os.listdir(unseen_real_dir) if f.endswith(('.jpg', '.png'))]
unseen_fake_images = [os.path.join(unseen_fake_dir, f) for f in os.listdir(unseen_fake_dir) if f.endswith(('.jpg', '.png'))]

unseen_paths = unseen_real_images + unseen_fake_images
unseen_labels = [0]*len(unseen_real_images) + [1]*len(unseen_fake_images)

# Prepare dataset and loader
unseen_dataset = DeepfakeDataset(unseen_paths, unseen_labels, transform)
unseen_loader = DataLoader(unseen_dataset, batch_size=1, shuffle=False)

# Run evaluation
model.eval()
correct = 0
total = 0
pred_real = 0
pred_fake = 0

print("\n🔍 Per-Image Predictions:\n")

with torch.no_grad():
    for idx, (img, label) in enumerate(unseen_loader):
        img, label = img.to(device), label.to(device)
        output = model(img).logits
        probs = torch.nn.functional.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

        label_str = "Fake" if label.item() == 1 else "Real"
        pred_str = "Fake" if pred == 1 else "Real"

        # Count predictions
        if pred == 1:
            pred_fake += 1
        else:
            pred_real += 1

        # Accuracy counter
        if pred == label.item():
            correct += 1
        total += 1

        # Print result
        print(f"{idx+1:03d}. Image: {unseen_paths[idx].split('/')[-1]} | Label: {label_str} | Predicted: {pred_str} | Confidence: {confidence:.2f}")

accuracy = 100 * correct / total
print(f"\n✅ Unseen Test Set Accuracy: {accuracy:.2f}%")
print(f"🧾 Total Predictions - Real: {pred_real}, Fake: {pred_fake}")


