import os
import time
import json
import requests
import yaml
from pathlib import Path
from urllib.parse import urlencode
from tqdm import tqdm
from PIL import Image
from io import BytesIO
import sys

class iNaturalistDownloader:
    def __init__(self, config_path="params.yaml"):
        print("🚀 Инициализация загрузчика...")
        print(f"📁 Ищу конфиг: {config_path}")
        
        # Получаем абсолютный путь
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.getcwd(), config_path)
        
        if not os.path.exists(config_path):
            print(f"❌ Файл {config_path} не найден!")
            print("📝 Создаю базовый конфиг...")
            self._create_default_config(config_path)
        
        # Читаем конфиг с правильной кодировкой
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
        except UnicodeDecodeError:
            with open(config_path, 'r', encoding='cp1251') as f:
                config_data = yaml.safe_load(f)
        
        self.config = config_data.get('download', {})
        print(f"✅ Конфиг загружен: {self.config.get('per_species', 0)} изображений на вид")
        
        # Путь для сохранения
        self.output_dir = Path(self.config.get('output_dir', 'data/raw'))
        print(f"📁 Изображения будут сохранены в: {self.output_dir.absolute()}")
        
        # Создаем папку
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ Папка создана/существует")
        
        self.metadata_file = self.output_dir / "metadata.json"
        self.metadata = self._load_metadata()
    
    def _create_default_config(self, config_path):
        """Создание конфига по умолчанию"""
        default_config = {
            'download': {
                'species': [
                    "Pantherophis guttatus",  # Кукурузная змея
                    "Python regius",          # Королевский питон
                    "Naja naja",              # Индийская кобра
                    "Boa constrictor",        # Удав обыкновенный
                    "Crotalus atrox"          # Техасский гремучник
                ],
                'per_species': 10,           # Меньше для теста
                'image_size': 'medium',
                'quality_grade': 'research',
                'license': 'cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa,cc0',
                'output_dir': 'data/raw',
                'api_endpoint': 'https://api.inaturalist.org/v1/observations',
                'max_retries': 3,
                'delay_between_requests': 0.5
            }
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(default_config, f, allow_unicode=True)
        print(f"✅ Создан конфиг: {config_path}")
    
    def _load_metadata(self):
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {"species": {}, "total_images": 0, "download_date": ""}
        return {"species": {}, "total_images": 0, "download_date": ""}
    
    def fetch_observations(self, species_name, count):
        """Получаем наблюдения с iNaturalist"""
        print(f"  🔍 Ищу {species_name}...")
        
        params = {
            'taxon_name': species_name,
            'quality_grade': self.config.get('quality_grade', 'research'),
            'photos': 'true',
            'per_page': min(30, count),
            'order_by': 'observed_on'
        }
        
        observations = []
        page = 1
        
        while len(observations) < count:
            params['page'] = page
            url = f"{self.config.get('api_endpoint')}?{urlencode(params)}"
            
            try:
                response = requests.get(url, timeout=10)
                if response.status_code != 200:
                    print(f"  ⚠️ Ошибка API: {response.status_code}")
                    break
                
                data = response.json()
                results = data.get('results', [])
                
                if not results:
                    break
                
                for obs in results:
                    if obs.get('photos') and len(obs['photos']) > 0:
                        observations.append(obs)
                        if len(observations) >= count:
                            break
                
                page += 1
                time.sleep(0.5)
                
            except Exception as e:
                print(f"  ⚠️ Ошибка запроса: {e}")
                break
        
        print(f"  ✅ Найдено {len(observations)} наблюдений")
        return observations
    
    def download_image(self, photo_data, species_dir, filename):
        """Скачиваем одно изображение"""
        url = photo_data.get('url', '')
        if not url:
            return False
        
        # Выбираем размер
        if 'square' in url:
            size_map = {
                'small': 'small',
                'medium': 'medium', 
                'large': 'large',
                'original': 'original'
            }
            target_size = self.config.get('image_size', 'medium')
            if target_size in size_map:
                url = url.replace('square', size_map[target_size])
        
        try:
            response = requests.get(url, timeout=10)
            if response.status_code != 200:
                return False
            
            # Сохраняем
            filepath = species_dir / f"{filename}.jpg"
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            return True
            
        except Exception as e:
            return False
    
    def download_species(self, species_name):
        """Загружаем все изображения для одного вида"""
        print(f"\n🐍 Обрабатываю: {species_name}")
        
        # Создаем папку для вида
        species_slug = species_name.replace(' ', '_').lower()
        species_dir = self.output_dir / species_slug
        species_dir.mkdir(exist_ok=True)
        
        # Сколько уже есть
        existing_files = list(species_dir.glob("*.jpg"))
        existing_count = len(existing_files)
        
        if existing_count >= self.config.get('per_species', 10):
            print(f"  ✅ Уже загружено: {existing_count} изображений")
            return existing_count
        
        # Сколько нужно скачать
        need_to_download = self.config.get('per_species', 10) - existing_count
        print(f"  📥 Нужно загрузить: {need_to_download} новых")
        
        # Получаем наблюдения
        observations = self.fetch_observations(species_name, need_to_download * 2)
        
        if not observations:
            print(f"  ⚠️ Нет наблюдений для загрузки")
            return existing_count
        
        # Скачиваем
        downloaded = 0
        for i, obs in enumerate(observations):
            if downloaded >= need_to_download:
                break
            
            if obs.get('photos'):
                photo = obs['photos'][0]
                filename = f"{species_slug}_{existing_count + downloaded:04d}"
                
                if self.download_image(photo, species_dir, filename):
                    downloaded += 1
                    
                    # Сохраняем метаданные
                    if species_name not in self.metadata['species']:
                        self.metadata['species'][species_name] = []
                    
                    self.metadata['species'][species_name].append({
                        'filename': f"{filename}.jpg",
                        'observation_id': obs.get('id'),
                        'url': photo.get('url', '')
                    })
            
            time.sleep(0.1)
        
        print(f"  ✅ Загружено новых: {downloaded} изображений")
        return existing_count + downloaded
    
    def run(self):
        """Основной метод"""
        print("\n" + "="*60)
        print("🐍 ЗАГРУЗКА ИЗОБРАЖЕНИЙ ЗМЕЙ С iNATURALIST")
        print("="*60)
        
        total_downloaded = 0
        
        # Для каждого вида
        for species in self.config.get('species', []):
            downloaded = self.download_species(species)
            total_downloaded += downloaded
        
        # Сохраняем метаданные
        self.metadata['total_images'] = total_downloaded
        self.metadata['download_date'] = time.strftime("%Y-%m-%d %H:%M:%S")
        
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2)
        
        # Отчет
        print("\n" + "="*60)
        print("📊 ИТОГО:")
        print(f"📁 Папка с данными: {self.output_dir.absolute()}")
        print(f"🖼️  Всего изображений: {total_downloaded}")
        
        # Показываем что загрузилось
        if self.output_dir.exists():
            print("\n📂 СОДЕРЖИМОЕ ПАПКИ:")
            for item in self.output_dir.iterdir():
                if item.is_dir():
                    count = len(list(item.glob("*.jpg")))
                    print(f"  📁 {item.name}: {count} изображений")
        
        print("="*60)
        return total_downloaded

def main():
    try:
        downloader = iNaturalistDownloader()
        return downloader.run()
    except Exception as e:
        print(f"\n❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        return 0

if __name__ == "__main__":
    images_count = main()
    if images_count > 0:
        print(f"\n🎉 УСПЕХ! Загружено {images_count} изображений")
        print("👉 Проверьте папку 'data/raw/' в вашем проекте")
    else:
        print("\n⚠️ Не удалось загрузить изображения")
    
    input("\nНажмите Enter для выхода...")