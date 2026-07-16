# test_import.py
from ultralytics import YOLO
import torch

print("✅ YOLO importado com sucesso!")

# Testa se o modelo carrega
try:
    model = YOLO('yolov8n.pt')
    print("✅ Modelo carregado com sucesso!")
    print(f"📊 Classes disponíveis: {len(model.names)}")
    
    # Testa dispositivo
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Dispositivo: {device}")
    
except Exception as e:
    print(f"❌ Erro: {e}")