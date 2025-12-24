import json
from pathlib import Path

def main():
    metadata_path = Path('data/raw/metadata.json')
    if metadata_path.exists():
        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        stats_text = []
        stats_text.append('=== DATASET STATISTICS ===')
        stats_text.append(f'Total images: {data.get("total_images", 0)}')
        stats_text.append(f'Download date: {data.get("download_date", "N/A")}')
        stats_text.append('')
        stats_text.append('Images per species:')
        
        species_data = data.get('species', {})
        for species, images in species_data.items():
            stats_text.append(f'  {species}: {len(images)}')
        
        result = '\n'.join(stats_text)
        print(result)
        
        # Сохраняем в файл
        reports_dir = Path('reports')
        reports_dir.mkdir(exist_ok=True)
        
        with open(reports_dir / 'stats.txt', 'w', encoding='utf-8') as f:
            f.write(result)
    else:
        print('No metadata found')

if __name__ == '__main__':
    main()