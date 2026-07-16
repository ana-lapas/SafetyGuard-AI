# src/config.py
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

class Config:
    # Modelo - prioriza modelo fine-tuned, fallback para base
    MODEL_PATH = os.getenv('MODEL_PATH', 'models/epi_model.pt')
    
    # Se o modelo fine-tuned não existir, usa o base
    if not Path(MODEL_PATH).exists():
        MODEL_PATH = 'yolov8n.pt'
    
    # Detecção
    # Exemplo de leitura inteligente
    CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', 0.3)) 
    FRAME_SKIP = int(os.getenv('FRAME_SKIP', 30))
    
    # Vídeo
    VIDEO_PATH = os.getenv('VIDEO_PATH', 'video/Construction-Site-Safety-Basics.mp4')
    
    # Hardware
    DEVICE = os.getenv('DEVICE', 'cpu')
    
    # Checkpoint
    CHECKPOINT_INTERVAL = int(os.getenv('CHECKPOINT_INTERVAL', 500))
    MAX_FRAMES = os.getenv('MAX_FRAMES', None)
    if MAX_FRAMES:
        MAX_FRAMES = int(MAX_FRAMES)