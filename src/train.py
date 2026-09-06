import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
import json
from pathlib import Path
import yaml
from PIL import Image
import numpy as np
import time

class SnakeDataset(Dataset):
    def __init__(self, split_file, transform=None, split='train'):
        with open(split_file, 'r', encoding='utf-8') as f:
            splits = json.load(f)
        
        self.image_paths = splits[split]['paths']
        self.labels = splits[split]['labels']
        self.label_mapping = splits['label_mapping']
        self.transform = transform
        self.split = split
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class SnakeClassifier:
    def __init__(self, config_path="params.yaml"):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.train_config = self.config['train']
        self.preprocess_config = self.config['preprocess']
        
        self.device = torch.device(
            self.train_config['device'] if torch.cuda.is_available() else 'cpu'
        )
        
        self.splits_file = Path("data/splits/dataset_splits.json")
        with open(self.splits_file, 'r', encoding='utf-8') as f:
            splits = json.load(f)
        
        all_labels = []
        for split in ['train', 'val', 'test']:
            all_labels.extend(splits[split]['labels'])
        
        self.num_classes = len(set(all_labels))
        
        # Модель
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Оптимизатор и функция потерь
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.train_config['learning_rate']
        )
        
        self.models_dir = Path(self.train_config['output_dir'])
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def _create_model(self):
        model_name = self.train_config['model_name']
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if self.train_config['pretrained'] else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        return model
    
    def _get_transforms(self, split):
        if split == 'train' and self.preprocess_config['augmentations']:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.Resize(self.preprocess_config['image_size']),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize(self.preprocess_config['image_size']),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
    
    def train_epoch(self, train_loader, epoch):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        print(f'Epoch {epoch+1}')
        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
    
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
    
            # Статистика
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        
        epoch_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0
        epoch_acc = 100. * correct / total if total > 0 else 0
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader):
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Проверяем метки
                if labels.max() >= self.num_classes:
                    continue
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_acc = 100. * correct / total if total > 0 else 0
        
        return val_loss, val_acc
    
    def train(self):
        train_transform = self._get_transforms('train')
        val_transform = self._get_transforms('val')
        
        train_dataset = SnakeDataset(self.splits_file, train_transform, 'train')
        val_dataset = SnakeDataset(self.splits_file, val_transform, 'val')
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=min(8, len(train_dataset)),  # Меньший batch для маленького датасета
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(4, len(val_dataset)),
            shuffle=False,
            num_workers=0
        )
        
        print(f"  Train: {len(train_dataset)} изображений")
        print(f"  Val: {len(val_dataset)} изображений")
        
        # Обучение
        best_val_acc = 0.0
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }

        for epoch in range(5):
            
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            val_loss, val_acc = self.validate(val_loader)
            
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'num_classes': self.num_classes,
                    'config': self.train_config
                }, self.models_dir / 'best_model.pth')
            
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': history,
            'config': self.train_config,
            'num_classes': self.num_classes
        }, self.models_dir / 'final_model.pth')
        
        import json
        with open(self.models_dir / 'training_history.json', 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)
        
        print(f"\nОбучение завершено")
        print(f"Лучшая точность на валидации: {best_val_acc:.2f}%")
        
        return history, best_val_acc

def main():
    classifier = SnakeClassifier()
    classifier.train()

if __name__ == "__main__":
    main()