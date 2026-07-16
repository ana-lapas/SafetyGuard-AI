#!/bin/bash
# run_safe.sh - Script seguro para executar localmente

echo "🔒 Modo Seguro - SafetyGuard AI"

# Verifica se o vídeo existe
if [ ! -f "video/Construction-Site-Safety-Basics.mp4" ]; then
    echo "❌ Vídeo não encontrado!"
    exit 1
fi

# Define threads baixas para CPU
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

# Limpa dados anteriores
mkdir -p data

# Processa APENAS 500 frames para teste (evita superaquecimento)
echo "📹 Processando primeiros 500 frames (teste)..."
python -c "
import sys
sys.path.insert(0, '.')
from src.video_processor import VideoProcessor
from src.config import Config

config = Config()
config.FRAME_SKIP = 70  # Maior skip
config.CONFIDENCE_THRESHOLD = 0.4  # Mais alto = menos detecções = menos CPU

processor = VideoProcessor(config)
df = processor.process_video('video/Construction-Site-Safety-Basics.mp4', max_frames=500)
df.to_csv('data/conformidade_epi.csv', index=False)
print(f'✅ Processado com sucesso! {len(df)} detecções')
"

# Se funcionou, processa o resto (opcional - com pausas)
echo "✅ Teste concluído. Para processar o vídeo completo, execute:"
echo "   python -m src.main --mode process --full"