from PIL import Image
import torch
import torchvision.transforms as transforms
import os

class SimpleWasteClassifier(torch.nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model_path = 'sample_data/output/simple_waste_model.pth'
if not os.path.exists(model_path):
    print('Model not found:', model_path)
    raise SystemExit(1)

model = SimpleWasteClassifier(num_classes=2)
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()

img_path = 'sample_data/images/sample_000.jpg'
if not os.path.exists(img_path):
    print('Sample image not found:', img_path)
    raise SystemExit(1)

image = Image.open(img_path).convert('RGB')
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
input_tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(input_tensor)
    probs = torch.softmax(output, dim=1)[0]
    pred = output.argmax(dim=1).item()

classes = ['No Waste', 'Waste Detected']
print('Prediction:', classes[pred])
print('Confidence:', float(probs[pred]))
print('Probabilities:', [float(p) for p in probs])
