#!/usr/bin/env python3
"""
Baixa dataset de EPIs do Roboflow
Versão: 2.0.0
"""
import os
from pathlib import Path
import json
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_ppe_dataset(api_key=None):
    """Baixa dataset de EPIs do Roboflow"""
    print("\n" + "="*60)
    print("📦 BAIXANDO DATASET DE EPIs")
    print("="*60)
    
    dataset_path = Path('data/ppe_dataset')
    dataset_path.mkdir(parents=True, exist_ok=True)
    
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key or "")
        project = rf.workspace("roboflow-58fyf").project("ppe-v2")
        version = project.version(5)
        
        print(f"\n📊 Dataset: PPE v2")
        print(f"📋 Classes: {version.classes}")
        print(f"📈 Versão: {version.version}")
        
        print("\n⏳ Baixando dataset...")
        dataset = version.download("yolov8", location=str(dataset_path))
        
        info = {
            'dataset_name': 'ppe-v2',
            'version': version.version,
            'classes': version.classes,
            'num_classes': len(version.classes),
            'download_path': str(dataset_path)
        }
        
        with open(dataset_path / 'dataset_info.json', 'w') as f:
            json.dump(info, f, indent=2)
        
        train_images = list((dataset_path / 'train' / 'images').glob('*'))
        val_images = list((dataset_path / 'val' / 'images').glob('*'))
        
        print(f"\n✅ Dataset baixado com sucesso!")
        print(f"📁 Local: {dataset_path}")
        print(f"🏷️  Classes: {', '.join(version.classes)}")
        print(f"📸 Imagens de treino: {len(train_images)}")
        print(f"📸 Imagens de validação: {len(val_images)}")
        
        return dataset
        
    except ImportError:
        print("❌ Roboflow não instalado. Instale com:")
        print("   pip install roboflow")
        return None
    except Exception as e:
        print(f"❌ Erro: {e}")
        return None

if __name__ == "__main__":
    download_ppe_dataset()