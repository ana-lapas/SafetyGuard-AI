# app.py - NOVO endpoint
import json

def health_check():
    """Endpoint para verificar saúde do serviço"""
    status = {
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(model.device) if model else 'unknown',
        'uptime': time.time() - start_time,
        'gpu_available': torch.cuda.is_available(),
        'gpu_memory': torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    }
    return json.dumps(status)
