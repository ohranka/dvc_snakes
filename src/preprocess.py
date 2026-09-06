import json
from pathlib import Path
from sklearn.model_selection import train_test_split

raw_dir = Path('data/raw')
folders = [d for d in raw_dir.iterdir() if d.is_dir()]

paths = []
labels = []
mapping = {}

for idx, folder in enumerate(folders):
    mapping[folder.name] = idx
    for img in folder.glob('*.jpg'):
        paths.append(str(img))
        labels.append(idx)

X_train, X_temp, y_train, y_temp = train_test_split(paths, labels, test_size=0.3)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5)

splits_dir = Path('data/splits')
splits_dir.mkdir(parents=True, exist_ok=True)

splits = {
    'train': {'paths': X_train, 'labels': y_train},
    'val': {'paths': X_val, 'labels': y_val},
    'test': {'paths': X_test, 'labels': y_test},
    'label_mapping': mapping
}

with open(splits_dir / 'dataset_splits.json', 'w') as f:
    json.dump(splits, f, indent=2)

print(f"Train: {len(X_train)} Val: {len(X_val)} Test: {len(X_test)}")