#!/usr/bin/env python3
"""
SafetyGuard AI - Main Entrypoint
Uso: python -m src.main [mode] [args]
"""
import argparse
import logging
import sys
import os
import subprocess
from pathlib import Path
from ultralytics import YOLO

# Adiciona src ao path
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from video_processor import VideoProcessor
from batch_processor import BatchVideoProcessor
from hardware_utils import get_optimal_device, get_cpu_optimization_settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def train_model(args):
    """Invoca o treinamento do modelo YOLO"""
    logger.info(f"🚀 Iniciando fine-tuning do modelo com {args.epochs} épocas...")
    model = YOLO('yolov8n.pt')
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=16,
        device='cpu',
        project='runs/detect',
        name='epi_finetune'
    )
    logger.info("✅ Treinamento concluído. Verifique a pasta 'runs/detect/epi_finetune'.")

def run_process_mode(args):
    """Executa processamento simples"""
    config = Config()
    config.FRAME_SKIP = args.skip
    config.CONFIDENCE_THRESHOLD = args.conf
    
    logger.info(f"🎬 Processando vídeo: {args.video}")
    
    device = get_optimal_device()
    if device == 'cpu':
        get_cpu_optimization_settings()
    
    processor = VideoProcessor(config)
    df = processor.process_video(args.video, max_frames=args.frames)
    
    Path(args.output).parent.mkdir(exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info(f"✅ Dados salvos em {args.output}")

def run_batch_mode(args):
    """Executa processamento em batches"""
    processor = BatchVideoProcessor(
        batch_size=args.batch,
        frame_skip=args.skip,
        confidence=args.conf
    )
    processor.setup_cpu_safe()
    df = processor.process_video_in_batches(args.video)
    
    Path(args.output).parent.mkdir(exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info(f"✅ Dados salvos em {args.output}")

def run_dashboard():
    """Executa o dashboard"""
    try:
        subprocess.run(['streamlit', 'run', 'dashboard/app.py', '--server.address', '0.0.0.0', '--server.port', '8501'], check=True)
    except FileNotFoundError:
        logger.error("Streamlit não encontrado.")

def main():
    parser = argparse.ArgumentParser(description='SafetyGuard AI CLI')
    subparsers = parser.add_subparsers(dest="mode", help="Modos de execução")

    # Comando: train
    train_parser = subparsers.add_parser("train", help="Treinar modelo")
    train_parser.add_argument("--data", default="data/dataset.yaml")
    train_parser.add_argument("--epochs", type=int, default=50)

    # Comando: process
    proc_parser = subparsers.add_parser("process")
    proc_parser.add_argument("--video", default="video/input.mp4")
    proc_parser.add_argument("--frames", type=int, default=None)
    proc_parser.add_argument("--skip", type=int, default=70)
    proc_parser.add_argument("--conf", type=float, default=0.3)
    proc_parser.add_argument("--output", default="data/conformidade_epi.csv")

    # Comando: batch
    batch_parser = subparsers.add_parser("batch")
    batch_parser.add_argument("--video", default="video/input.mp4")
    batch_parser.add_argument("--batch", type=int, default=5000)
    batch_parser.add_argument("--skip", type=int, default=70)
    batch_parser.add_argument("--conf", type=float, default=0.3)
    batch_parser.add_argument("--output", default="data/conformidade_epi.csv")

    # Comando: dashboard
    subparsers.add_parser("dashboard")

    args = parser.parse_args()

    if args.mode == "train":
        train_model(args)
    elif args.mode == "process":
        run_process_mode(args)
    elif args.mode == "batch":
        run_batch_mode(args)
    elif args.mode == "dashboard":
        run_dashboard()
    else:
        parser.print_help()

if __name__ == '__main__':
    main()