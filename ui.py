import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import transforms, models
import json
from pathlib import Path

class SnakeClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Классификатор змей")
        self.root.geometry("500x500")
        
        self.model = None
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        tk.Label(self.root, text="Классификатор змей", font=("Arial", 14)).pack(pady=10)
        
        self.load_btn = tk.Button(
            self.root,
            text="Загрузить изображение",
            command=self.load_image,
            height=2,
            width=20
        )
        self.load_btn.pack(pady=10)
        
        self.image_label = tk.Label(self.root, bg="white")
        self.image_label.pack(pady=10)
        self.image_label.config(width=300, height=200)
        
        self.result_label = tk.Label(self.root, text="", font=("Arial", 11))
        self.result_label.pack(pady=10)
    
    def load_model(self):
        try:
            import yaml
            with open('params.yaml', 'r') as f:
                config = yaml.safe_load(f)
            
            splits_file = Path('data/splits/dataset_splits.json')
            if splits_file.exists():
                with open(splits_file, 'r') as f:
                    splits = json.load(f)
                self.class_names = {v: k for k, v in splits['label_mapping'].items()}
            else:
                self.class_names = {
                    0: 'pantherophis_guttatus',
                    1: 'python_regius',
                    2: 'naja_naja',
                    3: 'boa_constrictor',
                    4: 'crotalus_atrox'
                }
            
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(self.class_names))
            
            model_path = Path('models') / 'best_model.pth'
            if not model_path.exists():
                model_path = Path('models') / 'final_model.pth'
            
            if model_path.exists():
                checkpoint = torch.load(model_path, map_location='cpu')
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                self.model = model
                
                self.transform = transforms.Compose([
                    transforms.Resize([224, 224]),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
                
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
    
    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
        if not file_path:
            return
        
        try:
            img = Image.open(file_path)
            img.thumbnail((300, 200))
            photo = ImageTk.PhotoImage(img)
            
            self.image_label.config(image=photo)
            self.image_label.image = photo
            
            self.classify_image(file_path)
            
        except Exception as e:
            print(f"Ошибка: {e}")
    
    def classify_image(self, image_path):
        if self.model is None:
            self.result_label.config(text="Модель не загружена")
            return
        
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            name_map = {
                'pantherophis_guttatus': 'Кукурузная змея',
                'python_regius': 'Королевский питон',
                'naja_naja': 'Индийская кобра',
                'boa_constrictor': 'Обыкновенный удав',
                'crotalus_atrox': 'Техасский гремучник'
            }
            
            class_name = self.class_names.get(predicted_class, f'Класс {predicted_class}')
            readable_name = name_map.get(class_name, class_name.replace('_', ' '))
            
            self.result_label.config(text=f"Вид: {readable_name}\nУверенность: {confidence*100:.1f}%")
            
        except Exception as e:
            self.result_label.config(text=f"Ошибка: {e}")

def main():
    root = tk.Tk()
    app = SnakeClassifierApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()