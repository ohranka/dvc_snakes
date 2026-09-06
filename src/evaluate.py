import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import json
import yaml
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix

class SnakeDataset(Dataset):
    def __init__(self, split_file, split='test'):
        with open(split_file, 'r') as f:
            data = json.load(f)
        self.paths = data[split]['paths']
        self.labels = data[split]['labels']
    
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        img = transforms.Resize([224, 224])(img)
        img = transforms.ToTensor()(img)
        img = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(img)
        return img, self.labels[idx]

with open('params.yaml', 'r') as f:
    config = yaml.safe_load(f)

splits_file = Path('data/splits/dataset_splits.json')
with open(splits_file, 'r') as f:
    splits = json.load(f)

num_classes = len(set(splits['train']['labels'] + splits['val']['labels'] + splits['test']['labels']))

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)
device = torch.device('cpu')

model_path = Path('models') / 'best_model.pth'
if not model_path.exists():
    model_path = Path('models') / 'final_model.pth'

checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])  # ← ИСПРАВЛЕНО!
model.to(device)
model.eval()

test_set = SnakeDataset(splits_file, 'test')
test_loader = DataLoader(test_set, batch_size=4, shuffle=False)

preds = []
labels = []

with torch.no_grad():
    for images, targets in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        preds.extend(predicted.cpu().numpy())
        labels.extend(targets.numpy())

accuracy = accuracy_score(labels, preds)
cm = confusion_matrix(labels, preds)

reports_dir = Path('reports')
reports_dir.mkdir(exist_ok=True)

results = {
    'accuracy': float(accuracy),
    'test_samples': len(test_set),
    'confusion_matrix': cm.tolist()
}

with open(reports_dir / 'evaluation_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"Test accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
print(f"Test samples: {len(test_set)}")
print(f"Confusion matrix:\n{cm}")