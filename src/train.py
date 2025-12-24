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
from tqdm import tqdm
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
        
        # Проверяем метки
        print(f"  📊 {split}: {len(self.image_paths)} изображений, метки: {set(self.labels)}")
        
        if self.labels:
            max_label = max(self.labels)
            min_label = min(self.labels)
            print(f"    Диапазон меток: {min_label} - {max_label}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Загружаем изображение
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            # Если ошибка, создаем черное изображение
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
        
        # Устройство
        self.device = torch.device(
            self.train_config['device'] if torch.cuda.is_available() else 'cpu'
        )
        print(f"📱 Использую устройство: {self.device}")
        
        # Загружаем метки для определения числа классов
        self.splits_file = Path("data/splits/dataset_splits.json")
        with open(self.splits_file, 'r', encoding='utf-8') as f:
            splits = json.load(f)
        
        # Автоматически определяем число классов
        all_labels = []
        for split in ['train', 'val', 'test']:
            all_labels.extend(splits[split]['labels'])
        
        self.num_classes = len(set(all_labels))
        print(f"🎯 Определено классов: {self.num_classes}")
        print(f"🏷️  Метки: {sorted(set(all_labels))}")
        
        # Модель
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Оптимизатор и функция потерь
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.train_config['learning_rate']
        )
        
        # Директории
        self.models_dir = Path(self.train_config['output_dir'])
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def _create_model(self):
        """Создание модели с автоматическим определением числа классов"""
        model_name = self.train_config['model_name']
        
        if model_name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if self.train_config['pretrained'] else None
            model = models.resnet18(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        elif model_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if self.train_config['pretrained'] else None
            model = models.efficientnet_b0(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        elif model_name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if self.train_config['pretrained'] else None
            model = models.mobilenet_v2(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        print(f"🧠 Модель: {model_name}, предобученная: {self.train_config['pretrained']}")
        return model
    
    def _get_transforms(self, split):
        """Трансформации для разных сплитов"""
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
        """Одна эпоха обучения"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Проверяем метки
            if labels.max() >= self.num_classes:
                print(f"⚠️ Ошибка: метка {labels.max()} при {self.num_classes} классах")
                continue
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Статистика
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': running_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0
        epoch_acc = 100. * correct / total if total > 0 else 0
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader):
        """Валидация"""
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
        """Полный цикл обучения"""
        print("=" * 60)
        print("🏋️‍♂️ ОБУЧЕНИЕ МОДЕЛИ")
        print("=" * 60)
        
        # DataLoaders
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
        
        print(f"📊 Данные:")
        print(f"  🏋️‍♂️ Train: {len(train_dataset)} изображений")
        print(f"  📊 Val: {len(val_dataset)} изображений")
        
        # Обучение
        best_val_acc = 0.0
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
        
        num_epochs = min(self.train_config['num_epochs'], 5)  # Меньше эпох для теста
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Обучающая эпоха
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # Валидация
            val_loss, val_acc = self.validate(val_loader)
            
            # Сохранение истории
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Сохранение лучшей модели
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
                print(f"  💾 Сохранена лучшая модель (acc: {val_acc:.2f}%)")
            
            epoch_time = time.time() - start_time
            
            print(f"  ⏱️  Epoch {epoch+1}/{num_epochs}: "
                  f"train_loss={train_loss:.4f}, train_acc={train_acc:.2f}%, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%, "
                  f"time={epoch_time:.1f}s")
        
        # Сохранение финальной модели
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': history,
            'config': self.train_config,
            'num_classes': self.num_classes
        }, self.models_dir / 'final_model.pth')
        
        import json
        with open(self.models_dir / 'training_history.json', 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)
        
        print(f"\n✅ Обучение завершено!")
        print(f"📁 Модели сохранены в: {self.models_dir}")
        print(f"🏆 Лучшая точность на валидации: {best_val_acc:.2f}%")
        
        return history, best_val_acc

def main():
    classifier = SnakeClassifier()
    classifier.train()

if __name__ == "__main__":
    main()