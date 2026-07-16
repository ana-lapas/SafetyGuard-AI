# src/hardware_utils.py
import torch
import logging
import subprocess
import re

logger = logging.getLogger(__name__)

def detect_gpu_compatibility():
    """Detecta se a GPU é compatível com o PyTorch"""
    if not torch.cuda.is_available():
        return False, "CUDA não disponível"
    
    try:
        # Tenta criar um tensor na GPU
        test_tensor = torch.zeros(1).cuda()
        del test_tensor
        torch.cuda.empty_cache()
        
        # Verifica a arquitetura da GPU
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU detectada: {gpu_name}")
        
        # RTX 50xx (Blackwell) NÃO é suportada no PyTorch estável atual
        if "5070" in gpu_name or "5080" in gpu_name or "5090" in gpu_name:
            return False, f"GPU {gpu_name} não suportada pelo PyTorch atual"
        
        return True, "GPU compatível"
        
    except Exception as e:
        return False, f"Erro na GPU: {e}"

def get_optimal_device():
    """Retorna o melhor dispositivo disponível"""
    is_compatible, msg = detect_gpu_compatibility()
    
    if is_compatible:
        logger.info(f"✅ {msg}")
        return 'cuda'
    else:
        logger.warning(f"⚠️ {msg}")
        logger.warning("🔄 Usando CPU com otimizações para evitar superaquecimento")
        return 'cpu'

def get_cpu_optimization_settings():
    """Configurações para CPU segura"""
    import os
    import psutil
    
    # Limita o número de threads para evitar superaquecimento
    cpu_count = psutil.cpu_count(logical=False) or 2
    safe_threads = max(1, cpu_count // 2)  # Usa no máximo metade dos núcleos
    
    os.environ['OMP_NUM_THREADS'] = str(safe_threads)
    os.environ['MKL_NUM_THREADS'] = str(safe_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(safe_threads)
    
    logger.info(f"🧠 CPU configurada para usar {safe_threads} threads (de {cpu_count} disponíveis)")
    
    return {
        'threads': safe_threads,
        'total_cores': cpu_count
    }