"""
Processamento de vídeo em batches para evitar sobrecarga
"""
import cv2
import pandas as pd
from ultralytics import YOLO
import time
import os
from pathlib import Path
import psutil
import logging
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

class BatchVideoProcessor:
    """Processador de vídeo em batches com checkpoint e recuperação"""
    
    def __init__(self, batch_size: int = 5000, frame_skip: int = 70, 
                 confidence: float = 0.3, model_path: str = 'models/epi_model.pt'):
        self.batch_size = batch_size
        self.frame_skip = frame_skip
        self.confidence = confidence
        self.model_path = model_path
        self.model = None
        self.all_data = []
        self.processed_batches = set()
        
    def setup_cpu_safe(self):
        """Configura CPU para evitar superaquecimento"""
        safe_threads = max(1, psutil.cpu_count(logical=False) // 2)
        os.environ['OMP_NUM_THREADS'] = str(safe_threads)
        os.environ['MKL_NUM_THREADS'] = str(safe_threads)
        logger.info(f"🔒 CPU configurada: {safe_threads} threads")
        
    def load_model(self):
        """Carrega o modelo com cache"""
        if self.model is None:
            logger.info("📦 Carregando modelo YOLOv8...")
            self.model = YOLO(self.model_path)
            logger.info("✅ Modelo carregado")
        return self.model
    
    def get_video_info(self, video_path: str) -> Dict:
        """Obtém informações do vídeo"""
        cap = cv2.VideoCapture(video_path)
        info = {
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        }
        cap.release()
        return info
    
    def process_batch(self, video_path: str, start_frame: int, end_frame: int) -> List[Dict]:
        """Processa um batch de frames"""
        logger.info(f"📦 Batch: frames {start_frame} a {end_frame}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Não foi possível abrir: {video_path}")
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        model = self.load_model()
        batch_data = []
        frame_count = start_frame
        processed = 0
        start_time = time.time()
        
        while frame_count < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            if frame_count % self.frame_skip != 0:
                continue
            
            results = model(frame, verbose=False, device='cpu')
            
            for r in results:
                if hasattr(r, 'boxes') and r.boxes is not None:
                    for box in r.boxes:
                        conf = float(box.conf)
                        if conf >= self.confidence:
                            batch_data.append({
                                'frame': frame_count,
                                'classe': model.names[int(box.cls)],
                                'confianca': conf
                            })
            
            processed += 1
            
            if processed % 50 == 0:
                elapsed = time.time() - start_time
                fps = processed / elapsed if elapsed > 0 else 0
                logger.debug(f"📊 {processed} frames | {len(batch_data)} detecções | {fps:.1f} FPS")
            
            if processed % 100 == 0:
                time.sleep(0.02)
        
        cap.release()
        logger.info(f"✅ Batch concluído: {len(batch_data)} detecções")
        return batch_data
    
    def process_video_in_batches(self, video_path: str, resume: bool = True) -> pd.DataFrame:
        """Processa vídeo completo em batches com checkpoint"""
        
        # Obtém informações
        info = self.get_video_info(video_path)
        total_frames = info['total_frames']
        
        logger.info(f"🎬 Analisando vídeo:")
        logger.info(f"   📹 Total de frames: {total_frames:,}")
        logger.info(f"   ⏱️  Duração: {total_frames/info['fps']:.0f}s")
        logger.info(f"   📦 Batch size: {self.batch_size}")
        
        # Calcula batches
        num_batches = (total_frames + self.batch_size - 1) // self.batch_size
        
        # Carrega checkpoints existentes
        if resume:
            self._load_checkpoints()
        
        for batch_idx in range(num_batches):
            if batch_idx in self.processed_batches:
                logger.info(f"⏭️  Batch {batch_idx+1} já processado, pulando...")
                continue
            
            start_frame = batch_idx * self.batch_size
            end_frame = min(start_frame + self.batch_size, total_frames)
            
            logger.info(f"\n{'='*50}")
            logger.info(f"🔄 Batch {batch_idx + 1}/{num_batches}")
            logger.info(f"{'='*50}")
            
            # Processa batch
            batch_data = self.process_batch(video_path, start_frame, end_frame)
            self.all_data.extend(batch_data)
            
            # Salva checkpoint
            self._save_checkpoint(batch_idx, batch_data)
            self.processed_batches.add(batch_idx)
            
            # Pausa entre batches
            if batch_idx < num_batches - 1:
                logger.info("⏸️  Pausa de 30 segundos para resfriar...")
                time.sleep(30)
        
        # Combina todos os resultados
        df_final = pd.DataFrame(self.all_data)
        
        # Gera relatório
        self._generate_report(df_final)
        
        return df_final
    
    def _save_checkpoint(self, batch_idx: int, data: List[Dict]):
        """Salva checkpoint do batch"""
        checkpoint_dir = Path('data/checkpoints')
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        df = pd.DataFrame(data)
        filepath = checkpoint_dir / f'batch_{batch_idx+1:03d}.csv'
        df.to_csv(filepath, index=False)
        logger.info(f"💾 Checkpoint salvo: {filepath}")
    
    def _load_checkpoints(self):
        """Carrega checkpoints existentes"""
        checkpoint_dir = Path('data/checkpoints')
        if not checkpoint_dir.exists():
            return
        
        for filepath in checkpoint_dir.glob('batch_*.csv'):
            try:
                batch_idx = int(filepath.stem.split('_')[1]) - 1
                df = pd.read_csv(filepath)
                self.all_data.extend(df.to_dict('records'))
                self.processed_batches.add(batch_idx)
                logger.info(f"↩️  Carregado checkpoint: {filepath} ({len(df)} detecções)")
            except Exception as e:
                logger.warning(f"⚠️  Erro ao carregar {filepath}: {e}")
    
    def _generate_report(self, df: pd.DataFrame):
        """Gera relatório final"""
        logger.info(f"\n{'='*50}")
        logger.info(f"🎉 PROCESSAMENTO COMPLETO!")
        logger.info(f"{'='*50}")
        logger.info(f"📊 Total de detecções: {len(df):,}")
        
        if not df.empty:
            logger.info(f"🏷️  Classes detectadas: {df['classe'].nunique()}")
            logger.info(f"📈 Confiança média: {df['confianca'].mean():.2%}")
            
            logger.info("\n📊 Top 10 classes:")
            for classe, count in df['classe'].value_counts().head(10).items():
                logger.info(f"   - {classe}: {count} detecções")