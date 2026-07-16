import cv2
import torch
import logging
import pandas as pd
from pathlib import Path
from ultralytics import YOLO  # ← Importa no topo!
import time
import psutil
import os

logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.device = self._get_device()
        self.data = []
        self.processed_frames = 0
        self._setup_cpu_safe_mode()
        self._load_model()
    
    def _get_device(self):
        """Detecta o melhor dispositivo disponível"""
        # Se config tem DEVICE, usa ele
        if hasattr(self.config, 'DEVICE') and self.config.DEVICE == 'cuda':
            if torch.cuda.is_available():
                return 'cuda'
        # Fallback para CPU
        return 'cpu'
        
    def _setup_cpu_safe_mode(self):
        """Configura modo seguro para CPU"""
        safe_threads = max(1, psutil.cpu_count(logical=False) // 2)
        os.environ['OMP_NUM_THREADS'] = str(safe_threads)
        os.environ['MKL_NUM_THREADS'] = str(safe_threads)
        logger.info(f"🔒 Modo seguro: {safe_threads} threads")
    
    def _load_model(self):
        """Carrega o modelo YOLO"""
        try:
            # Usa MODEL_PATH do config (pode ser yolov8n.pt ou epi_model.pt)
            model_path = getattr(self.config, 'MODEL_PATH', 'epi_model.pt')
            logger.info(f"📦 Carregando modelo: {model_path}")
            
            # Se o modelo não existe e é o epi_model.pt, baixa o base
            if not Path(model_path).exists():
                if "epi_model" in model_path:
                    logger.info("⚠️ Modelo fine-tuned não encontrado. Usando modelo base.")
                    model_path = 'yolov8n.pt'
                else:
                    logger.info("⬇️ Baixando modelo base...")
                    temp_model = YOLO('yolov8n.pt')
                    temp_model.save(model_path)
                    del temp_model
            
            self.model = YOLO(model_path)
            
            # Move para o dispositivo
            if hasattr(self.model, 'to'):
                self.model.to(self.device)
            
            logger.info(f"✅ Modelo carregado em {self.device}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar modelo: {e}")
            raise
    
    def _monitor_temperature(self):
        """Monitora temperatura da CPU (Linux apenas)"""
        try:
            import subprocess
            result = subprocess.run(
                ['sensors', 'coretemp-isa-0000'],
                capture_output=True, text=True
            )
            if 'Package id 0:' in result.stdout:
                temp_line = [l for l in result.stdout.split('\n') if 'Package id 0:' in l][0]
                temp = float(temp_line.split('+')[1].split('°')[0])
                if temp > 90:
                    logger.warning(f"🔥 Temperatura alta: {temp}°C - Reduzindo carga")
                    current = int(os.environ.get('OMP_NUM_THREADS', 2))
                    new_threads = max(1, current // 2)
                    os.environ['OMP_NUM_THREADS'] = str(new_threads)
                    os.environ['MKL_NUM_THREADS'] = str(new_threads)
        except:
            pass
    
    def process_video(self, video_path: str, max_frames: int = None) -> pd.DataFrame:
        """Processa vídeo com throttling para evitar superaquecimento"""
        if not self.model:
            raise RuntimeError("Modelo não carregado.")
            
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)
            
        logger.info(f"📹 Processando até {total_frames} frames...")
        
        start_time = time.time()
        frame_count = 0
        
        # Frame skip mais agressivo para CPU
        frame_skip = getattr(self.config, 'FRAME_SKIP', 35) * 2
        
        while frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Skip frames
            if frame_count % frame_skip != 0:
                continue
            
            # Monitora temperatura a cada 10 frames
            if frame_count % 10 == 0:
                self._monitor_temperature()
            
            # Inferência (CPU)
            try:
                results = self.model(frame, verbose=False, device='cpu')
            except Exception as e:
                logger.error(f"Erro na inferência do frame {frame_count}: {e}")
                continue
            
            # Extrai detecções
            for r in results:
                if hasattr(r, 'boxes') and r.boxes is not None:
                    for box in r.boxes:
                        conf = float(box.conf)
                        if conf >= getattr(self.config, 'CONFIDENCE_THRESHOLD', 0.3):
                            self.data.append({
                                'frame': frame_count,
                                'classe': self.model.names[int(box.cls)],
                                'confianca': conf
                            })
            
            # Log a cada 100 frames
            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                logger.info(f"📊 Frame {frame_count}/{total_frames} | {len(self.data)} detecções | {fps:.1f} FPS")
            
            # Pausa para resfriamento
            if frame_count % 50 == 0:
                time.sleep(0.05)
        
        cap.release()
        
        df = pd.DataFrame(self.data)
        logger.info(f"✅ Processamento concluído! {len(df)} detecções em {frame_count} frames")
        return df