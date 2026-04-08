# Detecção de Autódromo em Imagem de Satélite

Este projeto implementa a metodologia de processamento de imagem descrita no artigo para detecção automática de pistas de autódromo em imagens de satélite.

## Metodologia

O processo é dividido em **3 fases principais**:

### Fase 1: Pré-processamento
- Ajuste de contraste (remoção de valores < 50)
- Fechamento de buracos com elemento estruturante em cruz
- Diferenciação de tons usando fechamento morfológico com disco
- Inversão e equalização de histograma
- Reconstrução morfológica (hdome e hmin) para destacar bordas

### Fase 2: Detecção (Binarização)
- Análise do histograma da imagem processada
- Limiarização com thresholds inferior (17) e superior (240)
- Conversão para imagem binária

### Fase 3: Pós-processamento (Limpeza)
- Filtro de área grande (remove objetos brancos < 4000 pixels)
- Desconexão de ruídos com dilatação
- Filtro de área pequena (remove objetos < 40 pixels)
- Restauração da forma com erosão
- Limpeza final (remove objetos < 700 pixels)

### Fase 4: Validação
- Sobreposição do resultado na imagem original
- Visualização comparativa de todas as etapas
- Exportação de resultados

## Instalação

1. Instale as dependências:
```bash
pip install -r requirements.txt
```

## Uso

Execute o script principal:
```bash
python racetrack_detection.py
```

O script irá:
1. Processar a imagem `Autódromo.jpg`
2. Aplicar todas as fases da metodologia
3. Salvar os resultados intermediários na pasta `output/`
4. Exibir uma visualização comparativa

## Personalização

Você pode ajustar os parâmetros de detecção:

```python
detector = RacetrackDetector("Autódromo.jpg")
result = detector.run_full_pipeline(
    lower_threshold=17,  # Ajuste conforme necessário
    upper_threshold=240  # Ajuste conforme necessário
)
```

## Estrutura de Saída

A pasta `output/` conterá:
- `01_original_gray.png` - Imagem original em tons de cinza
- `02_preprocessed.png` - Resultado do pré-processamento
- `03_binary.png` - Imagem binarizada
- `04_cleaned_final.png` - Resultado final após limpeza
- `05_overlay.png` - Sobreposição na imagem original
- `resultados_completos.png` - Visualização comparativa completa

## Bibliotecas Utilizadas

- **OpenCV** - Manipulação básica de imagens e operações morfológicas
- **NumPy** - Operações numéricas e manipulação de arrays
- **scikit-image** - Operadores morfológicos avançados e reconstrução
- **matplotlib** - Visualização de resultados
- **scipy** - Processamento de sinais e imagens

## Requisitos

- Python 3.8+
- Imagem de satélite em formato JPEG/PNG

## Notas

- Os limiares de área e intensidade podem precisar de ajuste dependendo da resolução da imagem
- A metodologia foi otimizada para detecção de pistas de autódromo, mas pode ser adaptada para outras estruturas lineares
