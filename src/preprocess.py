import json
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split

print("🧪 ПРЕДОБРАБОТКА С ПРАВИЛЬНЫМ СОПОСТАВЛЕНИЕМ...")

# Загружаем конфиг
with open("params.yaml", 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# Получаем виды из конфига
species_from_config = config['download']['species']
print(f"🎯 Виды из конфига: {species_from_config}")

# Создаем mapping: имя_папки -> метка
label_mapping = {}
for idx, species_name in enumerate(species_from_config):
    # Преобразуем название вида в имя папки
    folder_name = species_name.replace(' ', '_').lower()
    label_mapping[folder_name] = idx

print(f"📁 Ожидаемые папки: {list(label_mapping.keys())}")

# Собираем данные
image_paths = []
labels = []
actual_mapping = {}

raw_dir = Path("data/raw")

# Получаем фактические папки
actual_folders = [d.name for d in raw_dir.iterdir() if d.is_dir()]
print(f"📁 Фактические папки: {actual_folders}")

# Сопоставляем папки с метками
for folder_name, label in label_mapping.items():
    species_dir = raw_dir / folder_name
    if species_dir.exists():
        images = list(species_dir.glob("*.jpg"))
        if images:
            for img in images:
                image_paths.append(str(img))
                labels.append(label)
            actual_mapping[folder_name] = label
            print(f"  ✅ {folder_name} -> метка {label}: {len(images)} изображений")
        else:
            print(f"  ⚠️ {folder_name}: нет изображений")
    else:
        print(f"  ❌ {folder_name}: папка не найдена")

print(f"📊 Всего изображений: {len(image_paths)}")
print(f"🏷️  Уникальные метки: {sorted(set(labels))}")

if len(image_paths) < 10:
    print("⚠️ Мало изображений для обучения!")
    print("💡 Увеличьте per_species в params.yaml")

# Разделение
if len(image_paths) > 1:
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels, 
        test_size=0.3,
        random_state=42,
        stratify=labels if len(set(labels)) > 1 else None
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp if len(set(y_temp)) > 1 else None
    )
else:
    print("❌ Недостаточно данных для разделения")
    exit(1)

# Сохраняем
splits_dir = Path("data/splits")
splits_dir.mkdir(parents=True, exist_ok=True)

splits = {
    'train': {'paths': X_train, 'labels': y_train},
    'val': {'paths': X_val, 'labels': y_val},
    'test': {'paths': X_test, 'labels': y_test},
    'label_mapping': actual_mapping,
    'config_mapping': label_mapping,
    'num_classes': len(set(labels))
}

with open(splits_dir / 'dataset_splits.json', 'w', encoding='utf-8') as f:
    json.dump(splits, f, indent=2)

print(f"\n✅ Сохранено в {splits_dir}/dataset_splits.json")
print(f"📊 Разделение: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
print(f"🎯 Классов: {len(set(labels))}, Метки: {sorted(set(labels))}")

# Показываем распределение по классам
print("\n📈 Распределение по классам:")
for label in sorted(set(labels)):
    train_count = y_train.count(label) if isinstance(y_train, list) else sum(y == label for y in y_train)
    val_count = y_val.count(label) if isinstance(y_val, list) else sum(y == label for y in y_val)
    test_count = y_test.count(label) if isinstance(y_test, list) else sum(y == label for y in y_test)
    
    # Находим имя папки для этой метки
    folder_name = [k for k, v in actual_mapping.items() if v == label][0]
    print(f"  Класс {label} ({folder_name}): Train={train_count}, Val={val_count}, Test={test_count}")