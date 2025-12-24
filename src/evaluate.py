import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import json
from pathlib import Path
import yaml
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt

# Копируем SnakeDataset прямо в этот файл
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

class ModelEvaluator:
    def __init__(self, config_path="params.yaml"):
        print("🧪 Инициализация оценщика модели...")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.evaluate_config = self.config['evaluate']
        self.train_config = self.config['train']
        self.preprocess_config = self.config['preprocess']
        
        # Устройство
        self.device = torch.device('cpu')
        print(f"📱 Использую устройство: {self.device}")
        
        # Файлы и директории
        self.splits_file = Path("data/splits/dataset_splits.json")  # ← ДОБАВЬТЕ ЭТУ СТРОКУ!
        self.models_dir = Path(self.train_config['output_dir'])
        self.reports_dir = Path(self.evaluate_config['output_dir'])
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"📁 Splits файл: {self.splits_file}")
        print(f"📁 Модели: {self.models_dir}")
        print(f"📁 Отчеты: {self.reports_dir}")
        
        # Загружаем модель
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()
    
    def _load_model(self):
        """Загрузка обученной модели"""
        print("🔄 Загрузка модели...")
        
        model_name = self.train_config['model_name']
        
        # Читаем число классов из splits
        if not self.splits_file.exists():
            raise FileNotFoundError(f"Файл splits не найден: {self.splits_file}")
        
        with open(self.splits_file, 'r', encoding='utf-8') as f:
            splits = json.load(f)
        
        num_classes = splits.get('num_classes', 5)
        print(f"🎯 Классов в датасете: {num_classes}")
        
        # Создаем модель
        if model_name == "resnet18":
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif model_name == "mobilenet_v2":
            model = models.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")
        
        # Загружаем веса
        model_path = self.models_dir / 'best_model.pth'
        if model_path.exists():
            print(f"📥 Загружаю модель из: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Модель загружена")
            print(f"📊 Точность при сохранении: {checkpoint.get('val_acc', 'N/A')}%")
        else:
            # Пробуем final_model.pth
            model_path = self.models_dir / 'final_model.pth'
            if model_path.exists():
                print(f"📥 Загружаю финальную модель из: {model_path}")
                checkpoint = torch.load(model_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Финальная модель загружена")
            else:
                raise FileNotFoundError(f"Модель не найдена в {self.models_dir}")
        
        return model
    
    def evaluate(self):
        """Оценка модели на тестовом наборе"""
        print("=" * 60)
        print("🧪 ОЦЕНКА МОДЕЛИ")
        print("=" * 60)
        
        # Проверяем файлы
        if not self.splits_file.exists():
            print(f"❌ Файл splits не найден: {self.splits_file}")
            return None
        
        # DataLoader для теста
        test_transform = transforms.Compose([
            transforms.Resize(self.preprocess_config['image_size']),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        test_dataset = SnakeDataset(self.splits_file, test_transform, 'test')
        test_loader = DataLoader(
            test_dataset,
            batch_size=min(4, len(test_dataset)),
            shuffle=False,
            num_workers=0
        )
        
        print(f"📊 Тестовый датасет: {len(test_dataset)} изображений")
        
        # Предсказания
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                
                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # Метрики
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted'
        )
        
        # Матрица ошибок
        cm = confusion_matrix(all_labels, all_preds)
        
        # Результаты
        results = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'test_samples': len(test_dataset),
            'confusion_matrix': cm.tolist(),
            'label_mapping': test_dataset.label_mapping
        }
        
        # Сохраняем результаты
        results_file = self.reports_dir / 'evaluation_results.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        # Вывод результатов
        print(f"\n📊 РЕЗУЛЬТАТЫ ОЦЕНКИ:")
        print(f"  🎯 Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
        print(f"  📍 Precision: {precision:.4f}")
        print(f"  🔍 Recall: {recall:.4f}")
        print(f"  ⚖️  F1-Score: {f1:.4f}")
        print(f"\n📁 Результаты сохранены в: {results_file}")
        
        # Матрица ошибок в текстовом виде
        print(f"\n📊 Матрица ошибок (строка = истинный класс, столбец = предсказанный):")
        for i, row in enumerate(cm):
            print(f"  Класс {i}: {row}")
        
        # Визуализация
        try:
            self._plot_results(cm, results)
        except ImportError:
            print("⚠️ matplotlib не установлен, пропускаю визуализацию")
        
        return results
    
    def _plot_results(self, cm, results):
        """Простая визуализация результатов"""
        # Матрица ошибок
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        tick_marks = np.arange(len(cm))
        plt.xticks(tick_marks, tick_marks)
        plt.yticks(tick_marks, tick_marks)
        
        # Добавляем числа
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        cm_path = self.reports_dir / 'confusion_matrix.png'
        plt.savefig(cm_path, dpi=150)
        plt.close()
        print(f"  📈 Матрица ошибок сохранена: {cm_path}")
        
        # График метрик
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        metrics_values = [results['accuracy'], results['precision'], 
                         results['recall'], results['f1_score']]
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(metrics_names, metrics_values, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
        plt.title('Model Evaluation Metrics')
        plt.ylabel('Score')
        plt.ylim([0, 1.1])
        
        # Добавляем значения
        for bar, val in zip(bars, metrics_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        metrics_path = self.reports_dir / 'metrics_plot.png'
        plt.savefig(metrics_path, dpi=150)
        plt.close()
        print(f"  📊 График метрик сохранен: {metrics_path}")

def main():
    try:
        evaluator = ModelEvaluator()
        evaluator.evaluate()
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0

if __name__ == "__main__":
    exit(main())