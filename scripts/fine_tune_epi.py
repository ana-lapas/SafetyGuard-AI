#!/usr/bin/env python3
"""
Fine-tuning do YOLOv8 para detecção de EPIs
Com suporte a CPU/GPU
"""
import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch
import logging
import time
import json
import shutil

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EPIFineTuner:
    def __init__(self, model_name='yolov8n.pt', data_yaml='data/ppe_dataset/data.yaml', device='cpu'):
        self.model_name = model_name
        self.data_yaml = data_yaml
        self.model = None
        self.device = device
        self.training_info = {}
        self.dataset_config = {}
        
    def _check_dataset(self):
        data_path = Path(self.data_yaml)
        if not data_path.exists():
            raise FileNotFoundError(f"❌ Dataset não encontrado: {self.data_yaml}")
        
        with open(data_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.dataset_config = config
        
        logger.info(f"📊 Dataset: {config.get('nc', 0)} classes")
        logger.info(f"   Classes: {config.get('names', {})}")
        
        if 'path' in config:
            base_path = Path(config['path'])
            train_path = base_path / config.get('train', 'train/images')
            val_path = base_path / config.get('val', 'val/images')
        else:
            yaml_dir = data_path.parent
            train_path = yaml_dir / config.get('train', '../train/images')
            val_path = yaml_dir / config.get('val', '../val/images')
        
        train_path = train_path.resolve()
        val_path = val_path.resolve()
        
        logger.info(f"   📁 Treino: {train_path}")
        logger.info(f"   📁 valação: {val_path}")
        
        if not train_path.exists():
            logger.error(f"❌ Pasta de treino não encontrada: {train_path}")
            return False
        
        train_images = list(train_path.glob('*.jpg')) + list(train_path.glob('*.png'))
        val_images = list(val_path.glob('*.jpg')) + list(val_path.glob('*.png')) if val_path.exists() else []
        
        logger.info(f"   📸 Imagens de treino: {len(train_images)}")
        logger.info(f"   📸 Imagens de valação: {len(val_images)}")
        
        return len(train_images) > 0
    
    def train(self, epochs=50, batch_size=16, imgsz=640):
        logger.info("\n" + "="*60)
        logger.info("🚀 INICIANDO FINE-TUNING DO YOLOv8")
        logger.info("="*60)
        
        logger.info(f"\n📊 Configuração:")
        logger.info(f"   - Modelo base: {self.model_name}")
        logger.info(f"   - Épocas: {epochs}")
        logger.info(f"   - Batch size: {batch_size}")
        logger.info(f"   - Tamanho imagem: {imgsz}")
        logger.info(f"   - Dispositivo: {self.device}")
        
        if not self._check_dataset():
            logger.error("❌ Dataset inválido")
            return None
        
        logger.info("\n📦 Carregando modelo base...")
        self.model = YOLO(self.model_name)
        
        try:
            logger.info("\n🏋️ Iniciando treinamento...")
            start_time = time.time()
            
            results = self.model.train(
                data=self.data_yaml,
                epochs=epochs,
                batch=batch_size,
                imgsz=imgsz,
                device=self.device,
                workers=2,
                patience=10,
                save=True,
                project='models/epi_finetune',
                name='exp1',
                exist_ok=True,
                verbose=True
            )
            
            training_time = time.time() - start_time
            
            logger.info("\n✅ Treinamento concluído!")
            logger.info(f"⏱️  Tempo total: {training_time/60:.1f} minutos")
            
            best_model_path = Path('models/epi_finetune/exp1/weights/best.pt')
            if best_model_path.exists():
                final_path = Path('models/epi_model.pt')
                final_path.parent.mkdir(exist_ok=True)
                shutil.copy(best_model_path, final_path)
                logger.info(f"💾 Modelo salvo em: {final_path}")
            else:
                logger.warning("⚠️ Modelo final não encontrado")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Erro no treinamento: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def valate(self):
        if not self.model:
            logger.error("❌ Modelo não carregado")
            return None
        
        logger.info("\n📊 valando modelo...")
        results = self.model.val(data=self.data_yaml, device=self.device)
        
        logger.info("\n📈 RESULTADOS DA valAÇÃO:")
        logger.info(f"   - mAP50: {results.box.map50:.4f}")
        logger.info(f"   - mAP50-95: {results.box.map:.4f}")
        logger.info(f"   - Precisão: {results.box.mp:.4f}")
        logger.info(f"   - Recall: {results.box.mr:.4f}")
        
        return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tuning YOLO para EPIs')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--model', type=str, default='yolov8n.pt')
    parser.add_argument('--data', type=str, default='data/ppe_dataset/data.yaml')
    parser.add_argument('--valate', action='store_true')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    
    args = parser.parse_args()
    
    tuner = EPIFineTuner(
        model_name=args.model,
        data_yaml=args.data,
        device=args.device
    )
    
    results = tuner.train(
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz
    )
    
    if args.valate and results:
        tuner.valate()

if __name__ == '__main__':
    main()
