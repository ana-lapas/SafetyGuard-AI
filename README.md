# 🛡️ SafetyGuard AI - Detecção de EPIs com Visão Computacional

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-8.4.95-green.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25.0-red.svg)](https://streamlit.io/)

> Sistema de detecção de Equipamentos de Proteção Individual (EPIs) usando YOLOv8 e visão computacional, focado em automação de conformidade industrial e eficiência operacional.

---

## 🚀 Valor de Negócio
O **SafetyGuard AI** foi desenhado para automatizar auditorias de segurança em ambientes industriais. Ao substituir a análise manual de horas de vídeo, o sistema permite uma resposta rápida a não conformidades, reduzindo custos operacionais e aumentando o nível de segurança no canteiro de obras.

---

## 🛠️ Desafios Técnicos e Soluções (Engenharia para Produção)
Como desenvolvedor, foquei em tornar este sistema pronto para produção, superando limitações de hardware e garantindo robustez:

*   **Processamento de Vídeos Longos (Robustez):** Vídeos longos podem causar travamentos ou perda de dados em caso de falhas. Implementei um `BatchVideoProcessor` que processa o vídeo em pequenos batches com **checkpoints automáticos**. Se o processo for interrompido, ele retoma exatamente de onde parou.
*   **Otimização de Hardware (CPU):** Fine-tuning e inferência de visão computacional são intensivos. Adicionei controle de *threads* (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`) e monitoramento de temperatura para garantir que o sistema não sobrecarregue servidores ou máquinas de desenvolvimento sem GPU dedicada.
*   **Containerização (Escalabilidade):** O uso de Docker com *multi-stage builds* garante que a imagem final seja leve e segura, separando as dependências de build do ambiente de execução (runtime). As políticas de recursos no `docker-compose` (`cpus`, `memory`) garantem isolamento em ambientes de orquestração.
*   **Ajuste Fino de Sensibilidade:** Reconhecendo que em segurança industrial o custo de um "Falso Negativo" (não detectar um risco) é maior, o sistema permite ajuste dinâmico do `confidence_threshold` via CLI ou dashboard, permitindo calibrar o modelo conforme a criticidade do ambiente.

---

## 📊 Resultados do Fine-tuning

| **Métrica** | **Modelo Base (YOLOv8n)** | **Modelo Fine-tuned** | **Melhoria** |
|-------------|---------------------------|----------------------|--------------|
| **Total EPIs** | **0%** | **43% mAP50** | ✅ **+43%** |

---

## 🚀 Instalação e Uso

### 1. Clonar o Repositório
```bash
git clone [https://github.com/ana-lapas/SafetyGuard-AI.git](https://github.com/ana-lapas/SafetyGuard-AI.git)
cd SafetyGuard-AI
```
### 2. Rodar com Docker (Ambiente Produção)
```bash
docker-compose up --build
```

---

## 📊 Resultados do Fine-tuning

### Antes vs Depois

| **Métrica** | **Modelo Base (YOLOv8n)** | **Modelo Fine-tuned** | **Melhoria** |
|-------------|---------------------------|----------------------|--------------|
| Capacetes (Hardhat) | 0 detecções | 48.8% mAP50 | ✅ +100% |
| Luvas (Gloves) | 0 detecções | 71.8% mAP50 | ✅ +100% |
| Máscaras (Mask) | 0 detecções | 33.2% mAP50 | ✅ +100% |
| **Total EPIs** | **0%** | **43% mAP50** | ✅ **+43%** |

### Desempenho por Classe

| **Classe** | **Precisão** | **Recall** | **mAP50** | **Status** |
|------------|--------------|------------|-----------|------------|
| Gloves (Luvas) | 79.2% | 67.0% | 71.8% | 🟢 Excelente |
| NO-Gloves | 53.2% | 40.6% | 41.8% | 🟡 Bom |
| Hardhat (Capacete) | 50.3% | 62.1% | 48.8% | 🟡 Bom |
| NO-Mask | 64.2% | 50.3% | 48.2% | 🟡 Bom |
| Mask (Máscara) | 33.7% | 42.9% | 33.2% | 🟠 Pode melhorar |
| NO-Hardhat | 32.0% | 26.7% | 14.1% | 🔴 Precisa de mais dados |

### 📈 Evolução do Treinamento (10 épocas)

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Box Loss:    2.13 → 1.80  📉 (15% de melhoria)
Cls Loss:    2.84 → 1.65  📉 (42% de melhoria)
mAP50:       0.21 → 0.43  📈 (105% de melhoria)
mAP50-95:    0.08 → 0.17  📈 (112% de melhoria)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## 🎯 O Problema e a Solução

### ❌ O Problema

O modelo YOLOv8n original (treinado no dataset COCO) **não reconhece EPIs** porque:

1. **Dataset COCO** contém apenas 80 classes genéricas (pessoa, carro, cadeira...)
2. **Nenhuma classe específica** para capacetes, coletes ou luvas
3. **Resultado:** Zero detecções de EPIs no vídeo de teste

### ✅ A Solução

**Fine-tuning** com dataset especializado de EPIs:

- **Dataset:** PPE-v2 (600 imagens, 6 classes)
- **Modelo base:** YOLOv8n
- **Épocas:** 10 (treinamento rápido)
- **Resultado:** Modelo especializado com **43% de precisão média**

### 🔄 Como Funcionou
```mermaid
graph LR
    A[YOLOv8n] --> B[Fine-tuning]
    B --> C[Modelo Especializado]
    C --> D(Detecta EPIs)
    C --> E(Analisa Conformidade)
    C --> F(Gera Relatórios)
```
---

## 🛠️ Tecnologias Utilizadas

| **Tecnologia** | **Versão** | **Função** |
|----------------|------------|------------|
| Python | 3.11 | Linguagem principal |
| YOLOv8 | 8.4.95 | Detecção de objetos |
| PyTorch | 2.13.0 | Framework de deep learning |
| Streamlit | 1.25.0 | Dashboard interativo |
| Plotly | 5.18.0 | Gráficos interativos |
| OpenCV | 4.8.0 | Processamento de vídeo |
| Docker | 24.0 | Containerização |

---

## 📁 Estrutura do Projeto

```
SafetyGuard-AI/
├── .github/
│   └── workflows/
│       └── ci.yml               # CI/CD Pipeline
├── src/
│   ├── main.py                  # Entrypoint principal
│   ├── config.py                # Configurações
│   ├── video_processor.py       # Processamento de vídeo
│   ├── batch_processor.py       # Processamento em batches
│   └── hardware_utils.py        # Detecção de hardware
├── dashboard/
│   └── app.py                   # Streamlit Dashboard
├── scripts/
│   ├── download_epi_dataset.py  # Download do dataset
│   ├── fine_tune_epi.py         # Fine-tuning do YOLO
│   └── test_epi_model.py        # Teste do modelo
├── models/
│   └── epi_model.pt             # Modelo fine-tuned
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
├── Makefile
└── README.md
```

---

## 🚀 Instalação e Uso

### 1. Clonar o Repositório

```bash
git clone https://github.com/ana-lapas/SafetyGuard-AI.git
cd SafetyGuard-AI
```

### 2. Criar Ambiente Virtual

```bash
# Com Python 3.11
python3.11 -m venv venv_311
source venv_311/bin/activate  # Linux/Mac
# venv_311\Scripts\activate   # Windows
```

### 3. Instalar Dependências

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 4. Baixar Dataset e Fazer Fine-tuning

```bash
# Baixa dataset de EPIs (600 imagens)
python scripts/download_epi_dataset.py

# Fine-tuning (10 épocas - ~10 minutos em CPU)
python scripts/fine_tune_epi.py --epochs 10 --batch 4 --imgsz 320 --device cpu
```

### 5. Processar Vídeo

```bash
# Processa vídeo com modelo fine-tuned
python -m src.main --mode batch --video video/seu_video.mp4 --conf 0.3
```

### 6. Rodar Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 🐳 Rodar com Docker

```bash
# Build da imagem
docker build -t safetyguard .

# Rodar container
docker run -it --rm \
  -v $(pwd):/app \
  -w /app \
  safetyguard \
  python scripts/fine_tune_epi.py --epochs 10 --batch 4 --imgsz 320 --device cpu
```

---

## 📊 Dashboard

O dashboard interativo mostra:

- 📊 **Métricas em tempo real:** Total de detecções, EPIs por trabalhador
- 🦺 **Análise de EPIs:** Distribuição por tipo, confiança média
- ⚠️ **Alertas de conformidade:** Frames com não conformidade
- 📈 **Evolução temporal:** Detecções ao longo do vídeo
- 📥 **Exportação:** CSV, relatórios, estatísticas

### Exemplo do Dashboard

```
+------------------------------------------+
|  🛡️ SafetyGuard AI - Análise de EPIs     |
+------------------------------------------+
| 📊 Total: 259  👷 Trab: 152  🦺 EPI: 188 |
+------------------------------------------+
| 📈 EPIs por Trabalhador: 1.24             |
| ✅ Conformidade: 82%                      |
+------------------------------------------+
| 🦺 Top Classes:                          |
|   1. hard_hat     ████████████ 87       |
|   2. safety_vest  ██████████  52       |
|   3. gloves       ████████    31       |
+------------------------------------------+
```

---

## 📈 Próximos Passos

- [ ] Aumentar dataset de EPIs (mais imagens)
- [ ] Treinar com mais épocas (50-100)
- [ ] Adicionar detecção em tempo real (webcam)
- [ ] Implementar API REST
- [ ] Adicionar notificações de alerta
- [ ] Integração com sistemas de segurança

---

## 🤝 Contribuições

Contribuições são bem-vindas! Por favor, leia o [CONTRIBUTING.md](CONTRIBUTING.md) para detalhes.

1. Fork o projeto
2. Crie sua branch (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

---

## 📝 Licença

MIT License - Veja o arquivo [LICENSE](LICENSE) para detalhes.

---

## 👤 Autor

**Ana Paula Leão**

- [LinkedIn](https://www.linkedin.com/in/ana-paula-leao)
- [GitHub](https://github.com/ana-lapas)
- [Portfólio](https://github.com/ana-lapas)

---

## 📚 Referências

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Framework de detecção
- [Dataset PPE-v2](https://universe.roboflow.com/roboflow-58fyf/ppe-v2) - Dataset de EPIs
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Streamlit](https://streamlit.io/) - Dashboard framework
- [Roboflow](https://roboflow.com/) - Dataset management

---

## 🙏 Agradecimentos

- Dataset PPE-v2 disponibilizado pela comunidade Roboflow
- Ultralytics pelo excelente framework YOLOv8
- Comunidade open-source por ferramentas incríveis

---

⭐ **Se este projeto te ajudou, deixe uma estrela no GitHub!** ⭐