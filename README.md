# Detecção automática de violência em vídeos: MobileNetV2 + Bi-LSTM × DenseNet121 + Bi-LSTM

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-RLVS%20%282.000%20v%C3%ADdeos%29-20BEFF?logo=kaggle&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%204050%20Laptop%206%20GB-76B900?logo=nvidia&logoColor=white)

Este repositório contém o código, os resultados e os modelos do Trabalho de Conclusão de Curso **"Detecção automática de violência em vídeos: uma análise comparativa de desempenho e eficiência computacional"**, apresentado ao curso de Engenharia de Computação da Universidade Federal do Pará (FACOMP, campus Castanhal) em 2026.

- **Autor:** Ciro Hiroji Kyushima
- **Orientadora:** Profa. Dra. Yomara Pinheiro Pires

O trabalho compara duas arquiteturas híbridas CNN + RNN na classificação binária de vídeos (**Violence** × **NonViolence**). As duas usam a mesma Bi-LSTM e o mesmo treinamento; apenas a rede convolucional muda. A comparação considera o desempenho preditivo e o custo computacional.

---

## Sumário

1. [Pergunta de pesquisa](#1-pergunta-de-pesquisa)
2. [Resumo dos resultados](#2-resumo-dos-resultados)
3. [Estrutura do repositório](#3-estrutura-do-repositório)
4. [Metodologia](#4-metodologia)
5. [Resultados](#5-resultados)
6. [Análise e discussão](#6-análise-e-discussão)
7. [Limitações e trabalhos futuros](#7-limitações-e-trabalhos-futuros)
8. [Tutorial de teste](#8-tutorial-de-teste)
9. [Referências principais](#9-referências-principais)

---

## 1. Pergunta de pesquisa

> Quais são as diferenças de desempenho entre as arquiteturas **MobileNetV2 + Bi-LSTM** e **DenseNet121 + Bi-LSTM** na classificação de vídeos em duas categorias, com violência e sem violência, considerando acurácia, precisão, recall, F1-score e custo computacional?

As duas CNNs representam filosofias opostas:

| | **MobileNetV2** (Sandler et al., 2018) | **DenseNet121** (Huang et al., 2017) |
|---|---|---|
| Objetivo de projeto | Eficiência: celulares e sistemas embarcados | Reaproveitar ao máximo as características ao longo da rede |
| Bloco principal | Residual invertido com gargalo linear e convoluções separáveis em profundidade | Bloco denso: cada camada recebe a concatenação dos mapas de todas as anteriores |
| Vetor por quadro (após GAP) | 1.280 valores | 1.024 valores |
| Expectativa | Menor custo | Maior capacidade de representação |

---

## 2. Resumo dos resultados

| Métrica (300 vídeos de teste) | MobileNetV2 + Bi-LSTM | DenseNet121 + Bi-LSTM |
|---|:---:|:---:|
| Acurácia | 97,00% | 97,33% |
| Precisão (Violence) | 97,32% | 97,97% |
| Recall (Violence) | 96,67% | 96,67% |
| F1-score (Violence) | 96,99% | 97,32% |
| VP / FN / FP / VN | 145 / 5 / 4 / 146 | 145 / 5 / 3 / 147 |
| **Custo** | | |
| Parâmetros (total) | **2,65 M** | 7,37 M |
| Parâmetros treináveis | 2,06 M | **1,15 M** |
| Operações por vídeo | **2,60 GFLOPs** | 22,46 GFLOPs |
| Tamanho do modelo | **10,5 MB** | 28,8 MB |
| Tempo de treino (50 épocas) | 25,9 min | **13,9 min** |
| Tempo médio por época | 30,6 s | **16,3 s** |
| Latência de inferência em GPU | 42,7 ms/vídeo | **13,5 ms/vídeo** |
| Pico de VRAM / RAM | 632 MB / 5,9 GB | 866 MB / 6,1 GB |

**Em uma frase:** os dois modelos acertam praticamente os mesmos vídeos (a diferença é de **um** vídeo em 300), mas a DenseNet121, mesmo fazendo **8,6× mais operações**, treinou **1,9× mais rápido** e classificou **3,2× mais rápido** na GPU. Já a MobileNetV2 é **2,8× menor** em parâmetros e em arquivo, vantagem que importa em dispositivos sem GPU.

---

## 3. Estrutura do repositório

```text
Comparativo_CNN_Hibrida/
├── custo_computacional.py      # módulo compartilhado: monitor de custo, FLOPs, latência e gráfico comparativo
├── divisao_dados.json          # divisão fixa treino/validação/teste (nomes dos vídeos de cada conjunto)
├── comparacao_custo.png        # gráfico comparativo de custo entre os dois modelos
├── requirements.txt            # ambiente usado nos experimentos (Python 3.10.11)
├── testar_modelo.py            # script do tutorial de teste (seção 8)
├── MobileNetV2/
│   ├── MobileNetV2_BiLSTM.ipynb
│   └── resultados/
│       ├── MobileNetV2_BiLSTM.keras        # modelo final (pesos da melhor época)
│       ├── melhores_pesos.weights.h5       # checkpoint da melhor época
│       ├── resultados.json                 # métricas, custo por época e histórico de treino
│       ├── curvas_aprendizado.png
│       ├── custo_treinamento.png
│       └── matriz_confusao.png
└── DenseNet121/
    ├── DenseNet121_BiLSTM.ipynb
    └── resultados/
        ├── resultados.json
        ├── curvas_aprendizado.png
        ├── custo_treinamento.png
        └── matriz_confusao.png
```

> O modelo treinado da DenseNet121 (~28,8 MB) não está no repositório. Ele é gerado ao executar o notebook `DenseNet121/DenseNet121_BiLSTM.ipynb` (seção 8, passo 5).

Pastas criadas durante a execução, que não precisam ir para o Git: `videos/` (dataset), `MobileNetV2/dados/` e `DenseNet121/dados/` (cache de quadros, ~1,1 GB cada) e `*/resultados/execucao_seed*/` (saídas de cada nova execução).

---

## 4. Metodologia

### 4.1 Visão geral

Os dois notebooks têm o mesmo código em todas as etapas. Mudam apenas a CNN e a camada de normalização de entrada que cada CNN espera. O custo computacional é medido pelo módulo `custo_computacional.py`, usado da mesma forma pelos dois.

```mermaid
flowchart LR
    A["Vídeo RLVS<br/>(~5 s)"] --> B["16 quadros<br/>igualmente espaçados<br/>112×112 RGB"]
    B --> C["Normalização<br/>da CNN"]
    C --> D["CNN por quadro<br/>(TimeDistributed)<br/>MobileNetV2 ou DenseNet121"]
    D --> E["Global Average Pooling<br/>16×1280 ou 16×1024"]
    E --> F["Bi-LSTM<br/>32 + 32 unidades"]
    F --> G["Densas ReLU<br/>256 → 128 → 64 → 32"]
    G --> H["Softmax<br/>NonViolence / Violence"]
```

### 4.2 Conjunto de dados: Real Life Violence Situations (RLVS)

O [RLVS](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (Soliman et al., 2019) reúne **2.000 vídeos curtos do YouTube** (média de ~5 s): 1.000 com brigas reais em ambientes variados e 1.000 com atividades do dia a dia (esportes, refeições, caminhadas). Os vídeos variam em qualidade, ângulo e iluminação, e parte deles vem de câmeras de segurança. O dataset é balanceado.

A divisão foi feita em duas etapas, com `stratify`, `shuffle=True` e `random_state=42`:

| Conjunto | Vídeos | NonViolence | Violence | Proporção | Uso |
|---|:---:|:---:|:---:|:---:|---|
| Treino | 1.360 | 680 | 680 | 68% | Ajuste dos pesos |
| Validação | 340 | 170 | 170 | 17% | Parada antecipada, redução da taxa de aprendizado e escolha da melhor época |
| Teste | 300 | 150 | 150 | 15% | Avaliação final, feita uma única vez |

1. 300 vídeos são separados para o teste final.
2. Os 1.700 restantes são divididos em 80% para treino e 20% para validação.

Os nomes dos vídeos de cada conjunto ficam gravados em `divisao_dados.json`. O segundo notebook lê esse arquivo em vez de dividir de novo, o que garante que os dois modelos vejam exatamente os mesmos vídeos. Cada notebook imprime um identificador da divisão (`195ac1bfd3`), que precisa ser o mesmo nos dois.

### 4.3 Preparação dos vídeos

- **Amostragem temporal:** 16 quadros igualmente espaçados ao longo de todo o vídeo. Em um vídeo de 150 quadros, por exemplo, 1 quadro a cada 9, cobrindo ~4,5 s. Vídeos sem 16 quadros legíveis seriam descartados; nenhum foi.
- **Resolução:** 112×112 pixels em RGB (`cv2.INTER_AREA`). A ideia inicial era usar 224×224, o padrão da ImageNet, mas a resolução foi reduzida por limitação de memória. O redimensionamento não preserva a proporção original.
- **Cache:** os quadros são extraídos uma única vez e salvos como `uint8` em `dados/frames_uint8.npy`. O arquivo tem forma `(2000, 16, 112, 112, 3)` e é lido por *memory-map*.
- **Normalização** (feita dentro do modelo, de modo que o modelo salvo recebe pixels de 0 a 255):
  - MobileNetV2: `x / 127,5 − 1` → intervalo [−1, 1]
  - DenseNet121: `x / 255`, seguido de padronização por canal com a média e o desvio padrão da ImageNet

**Aumento de dados**, aplicado apenas no treino. A transformação é sorteada uma vez por vídeo e aplicada igualmente a todos os 16 quadros, para que a Bi-LSTM não confunda a mudança com movimento:

| Transformação | Parâmetro |
|---|---|
| Espelhamento horizontal | probabilidade de 50% |
| Recorte aleatório | 80% a 100% do quadro, redimensionado de volta para 112×112 |
| Contraste | multiplicado por um fator entre 0,8 e 1,2 |
| Brilho | deslocamento de −20 a +20 níveis |
| Tons de cinza | probabilidade de 20% (simula câmeras noturnas) |

### 4.4 Modelos

Os dois modelos seguem a estrutura LRCN de Donahue et al. (2015). A mesma CNN, com os mesmos pesos, processa cada um dos 16 quadros (`TimeDistributed`), e a sequência de vetores segue para a Bi-LSTM.

| Etapa | MobileNetV2 + Bi-LSTM | DenseNet121 + Bi-LSTM |
|---|---|---|
| Entrada | 16 × 112 × 112 × 3 | 16 × 112 × 112 × 3 |
| CNN pré-treinada (ImageNet) | MobileNetV2, sem topo | DenseNet121, sem topo |
| Vetor por quadro (GAP) | 1.280 | 1.024 |
| Dropout | 0,25 | 0,25 |
| Bi-LSTM | 32 unidades por sentido → 64 | 32 unidades por sentido → 64 |
| Camadas densas (ReLU, dropout 0,25) | 256, 128, 64, 32 | 256, 128, 64, 32 |
| Saída | Softmax, 2 classes | Softmax, 2 classes |
| Parâmetros totais | 2.654.050 | 7.368.034 |
| Parâmetros treináveis | 2.059.426 | 1.145.634 |
| Parte da CNN liberada para ajuste fino | **73,7%** dos pesos da CNN | **11,6%** dos pesos da CNN |

**Ajuste fino:** nas duas redes, apenas as **40 últimas camadas** da CNN são treináveis. As camadas de *batch normalization* dentro desse trecho continuam congeladas. Como as redes têm profundidades e distribuições de pesos diferentes, "40 camadas" corresponde a proporções bem diferentes dos parâmetros (última linha da tabela). A seção 6.3 discute esse ponto.

Um vídeo é classificado como **Violence** quando a probabilidade dessa classe passa de 50%.

> **Precisão mista.** Os notebooks ativam `tf.keras.mixed_precision.set_global_policy("mixed_float16")`: as operações rodam em float16 na GPU, com a saída em float32. Esse detalhe pesa na análise de custo (seção 6.2).

### 4.5 Treinamento

| Configuração | Valor |
|---|---|
| Otimizador | Adam, taxa de aprendizado inicial de 1 × 10⁻⁴ |
| Função de perda | Entropia cruzada com *label smoothing* de 0,1 |
| Tamanho do lote | 32 vídeos |
| Épocas | até 50 |
| Parada antecipada | após 10 épocas sem melhora da perda de validação |
| Redução da taxa de aprendizado | × 0,6 após 5 épocas sem melhora, com mínimo de 1 × 10⁻⁶ |
| Modelo final | pesos da época com menor perda de validação (`ModelCheckpoint`) |
| Semente | 42 (Python, NumPy e TensorFlow) |

Com *label smoothing* de 0,1 em duas classes, o rótulo de um vídeo violento passa de [0, 1] para [0,05; 0,95]. Por isso a perda nunca chega a zero: o mínimo teórico é ≈ 0,199.

### 4.6 Avaliação

A classe **Violence** é a positiva. Com a matriz de confusão (VP, FN, FP, VN), são calculadas a acurácia, a precisão, o recall e o F1-score. O **recall da classe Violence** é a métrica mais importante neste contexto: um falso negativo é uma agressão real que não chega ao operador, enquanto um falso positivo custa apenas uma verificação a mais.

O custo computacional é medido pelo `custo_computacional.py`:

| Indicador | Como é medido |
|---|---|
| Tempo por época | `time.perf_counter`; a média exclui a 1ª época, que inclui a compilação do grafo e o *autotuning* do cuDNN |
| Pico de VRAM | `tf.config.experimental.get_memory_info(...)["peak"]`, zerado no início de cada época |
| Pico de RAM | RSS do processo (`psutil`), amostrado ao fim de cada lote de treino e de validação |
| Operações por vídeo | CNN: *profiler* do TensorFlow em 1 quadro × 16. Bi-LSTM e densas: contagem analítica. 1 multiplicação-adição = 2 FLOPs |
| Latência de inferência | Mediana de 50 execuções após 10 de aquecimento, com lote de 1 vídeo já pré-processado, incluindo a cópia RAM ↔ GPU |
| Tamanho do modelo | Tamanho do arquivo `.keras` salvo |

### 4.7 Ambiente

| Componente | Especificação |
|---|---|
| Notebook | Dell G15 5530 |
| Processador | Intel Core i5-13450HX (10 núcleos) |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6 GB de VRAM (*compute capability* 8.9) |
| RAM | 16 GB |
| Sistema | Windows 11 |
| Software | Python 3.10.11, TensorFlow/Keras 2.10, OpenCV, scikit-learn |

Os dois modelos foram treinados no mesmo computador, com o kernel reiniciado e os demais programas fechados antes de cada execução.

---

## 5. Resultados

### 5.1 Treinamento

Os dois modelos usaram as 50 épocas. A parada antecipada não chegou a ser acionada, porque a perda de validação continuou melhorando até o fim.

| Indicador | MobileNetV2 + Bi-LSTM | DenseNet121 + Bi-LSTM |
|---|:---:|:---:|
| Melhor época (menor perda de validação) | 42 | 47 |
| Perda de validação na melhor época | 0,2396 | 0,2640 |
| Acurácia de validação na melhor época | 97,94% (333/340) | 96,76% (329/340) |
| Acurácia de treino na melhor época | 99,63% | 98,90% |
| Diferença treino − validação | 1,7 p.p. | 2,1 p.p. |
| Reduções da taxa de aprendizado (fim da época) | 37 e 47 | 24, 33 e 43 |
| Primeira época com validação ≥ 90% | 7ª (3,6 min) | 10ª (3,0 min) |
| Tempo até a melhor época | 21,4 min | 13,0 min |

<p align="center">
  <img src="MobileNetV2/resultados/curvas_aprendizado.png" alt="Curvas de aprendizado da MobileNetV2 + Bi-LSTM" width="900"><br>
  <em>Curvas de aprendizado da MobileNetV2 + Bi-LSTM</em>
</p>

<p align="center">
  <img src="DenseNet121/resultados/curvas_aprendizado.png" alt="Curvas de aprendizado da DenseNet121 + Bi-LSTM" width="900"><br>
  <em>Curvas de aprendizado da DenseNet121 + Bi-LSTM</em>
</p>

- **Convergência rápida.** As duas redes passam de 90% de acurácia de validação em 3 a 4 minutos, efeito provável da transferência de aprendizado da ImageNet.
- **Validação acima do treino no início.** Isso é esperado: o treino vê vídeos com aumento de dados e dropout ativo, e a validação não.
- **Sobreajuste baixo.** A diferença entre treino e validação na melhor época ficou em 1,7 p.p. (MobileNetV2) e 2,1 p.p. (DenseNet121).
- **Estabilidade.** A MobileNetV2 oscilou bem mais na validação. Entre as épocas 4 e 6, a acurácia caiu de 88,5% para 72,4% e voltou a 93,2% na 7ª. Da época 11 em diante, o desvio padrão da acurácia de validação foi de 2,1 p.p. na MobileNetV2 e de 1,25 p.p. na DenseNet121, cuja maior queda nesse trecho foi de 2,4 p.p.

### 5.2 Desempenho no conjunto de teste

<table align="center">
  <tr>
    <td align="center"><img src="MobileNetV2/resultados/matriz_confusao.png" alt="Matriz de confusão da MobileNetV2 + Bi-LSTM" width="380"><br><em>(a) MobileNetV2 + Bi-LSTM</em></td>
    <td align="center"><img src="DenseNet121/resultados/matriz_confusao.png" alt="Matriz de confusão da DenseNet121 + Bi-LSTM" width="380"><br><em>(b) DenseNet121 + Bi-LSTM</em></td>
  </tr>
</table>

| Métrica | MobileNetV2 + Bi-LSTM | DenseNet121 + Bi-LSTM |
|---|:---:|:---:|
| VP / FN / FP / VN | 145 / 5 / 4 / 146 | 145 / 5 / 3 / 147 |
| Acurácia | 97,00% | 97,33% |
| Precisão (Violence) | 97,32% | 97,97% |
| Recall (Violence) | 96,67% | 96,67% |
| F1-score (Violence) | 96,99% | 97,32% |
| Recall (NonViolence) | 97,33% | 98,00% |
| F1-score médio entre classes | 97,00% | 97,33% |

- A DenseNet121 acertou 292 dos 300 vídeos e a MobileNetV2 acertou 291. A diferença está **inteiramente nos falsos positivos** (3 contra 4).
- Os dois modelos deixaram de detectar os mesmos **5 de 150 vídeos violentos** (recall de 96,67%): cerca de 1 agressão a cada 30 passaria despercebida.
- Nos dois casos, o recall ficou abaixo da precisão: os modelos erram mais por **não detectar** violência do que por gerar alarme falso.
- Como o teste é balanceado e os erros se dividem entre as classes, o F1 médio é praticamente igual à acurácia e não acrescenta informação.

### 5.3 Custo computacional

<p align="center">
  <img src="comparacao_custo.png" alt="Comparação do custo computacional entre os modelos" width="900"><br>
  <em>Parâmetros, operações, tamanho, tempos, memória e acurácia dos dois modelos (azul: MobileNetV2; laranja: DenseNet121)</em>
</p>

| Indicador | MobileNetV2 | DenseNet121 | Razão |
|---|:---:|:---:|:---:|
| Parâmetros totais | 2,65 M | 7,37 M | DenseNet 2,8× maior |
| Parâmetros treináveis | 2,06 M | 1,15 M | MobileNetV2 1,8× maior |
| Operações por vídeo | 2,60 GFLOPs | 22,46 GFLOPs | DenseNet 8,6× maior |
| Tamanho do arquivo | 10,5 MB | 28,8 MB | DenseNet 2,8× maior |
| Tempo total de treino | 25,9 min | 13,9 min | MobileNetV2 1,9× mais lenta |
| Tempo por época (sem a 1ª) | 30,6 s (27–32 s) | 16,3 s (16–17 s) | MobileNetV2 1,9× mais lenta |
| Latência por vídeo (GPU) | 42,7 ms | 13,5 ms | MobileNetV2 3,2× mais lenta |
| Vídeos por segundo (lote 1) | ~23 | ~74 | |
| Pico de VRAM | 632 MB | 866 MB (só na 1ª época; depois ~612 MB) | |
| Pico de RAM | 5,9 GB | 6,1 GB | ≈ igual |

<p align="center">
  <img src="MobileNetV2/resultados/custo_treinamento.png" alt="Custo do treinamento da MobileNetV2 + Bi-LSTM" width="900"><br>
  <em>Custo do treinamento da MobileNetV2 + Bi-LSTM: (a) tempo por época, (b) pico de memória, (c) acurácia em função do tempo</em>
</p>

<p align="center">
  <img src="DenseNet121/resultados/custo_treinamento.png" alt="Custo do treinamento da DenseNet121 + Bi-LSTM" width="900"><br>
  <em>Custo do treinamento da DenseNet121 + Bi-LSTM: (a) tempo por época, (b) pico de memória, (c) acurácia em função do tempo</em>
</p>

- **Memória:** praticamente constante durante todo o treino. A VRAM ficou entre ~610 e ~630 MB, longe dos 6 GB da placa. A RAM ficou entre 5,3 e 6,1 GB nos dois modelos. O pico de 866 MB da DenseNet121 acontece apenas na 1ª época, durante a compilação e o *autotuning*.
- **Tempo:** a 1ª época é mais lenta nos dois modelos (43 s e 32 s) por causa da compilação. Nas demais, a DenseNet121 é quase duas vezes mais rápida e mais regular.

---

## 6. Análise e discussão

Esta seção aprofunda a discussão do TCC com testes estatísticos e números derivados diretamente dos arquivos `resultados.json`.

### 6.1 Desempenho: os modelos são estatisticamente indistinguíveis

A diferença de 0,33 p.p. de acurácia equivale a **um único vídeo**. Três verificações mostram que ela está dentro do ruído:

**Intervalos de confiança de 95% (Wilson)**

| Métrica | MobileNetV2 | DenseNet121 |
|---|:---:|:---:|
| Acurácia | 97,0% [94,4% – 98,4%] | 97,3% [94,8% – 98,6%] |
| Recall (Violence) | 96,7% [92,4% – 98,6%] | 96,7% [92,4% – 98,6%] |
| Precisão (Violence) | 97,3% [93,3% – 99,0%] | 98,0% [94,2% – 99,3%] |

Os intervalos se sobrepõem quase por completo.

**A ordem se inverte entre validação e teste.** Na validação, a MobileNetV2 acertou 4 vídeos a mais (333 × 329 de 340); no teste, a DenseNet121 acertou 1 a mais. Como a validação foi usada para escolher a melhor época, ela tende a ser otimista. Mesmo assim, a inversão indica que a variação natural é de alguns vídeos, maior que a diferença observada no teste.

**Conclusão:** neste dataset, a maior capacidade de representação da DenseNet121 não se traduziu em ganho preditivo mensurável. Uma explicação plausível é que as características da ImageNet já separam bem as duas classes do RLVS nos dois casos, e os poucos vídeos difíceis são difíceis para ambos (os dois têm exatamente 5 falsos negativos).

### 6.2 FLOPs × tempo real

O resultado mais interessante do trabalho é que **o modelo com 8,6× mais operações foi o mais rápido**. Dividir as operações pela latência mostra quanto cada modelo aproveita da GPU:

| | Operações por vídeo | Latência | Vazão efetiva |
|---|:---:|:---:|:---:|
| MobileNetV2 + Bi-LSTM | 2,60 GFLOPs | 42,7 ms | **~61 GFLOP/s** |
| DenseNet121 + Bi-LSTM | 22,46 GFLOPs | 13,5 ms | **~1.665 GFLOP/s** |

A DenseNet121 extraiu **~27× mais operações por segundo** da mesma GPU. Os FLOPs medem a quantidade de cálculo, mas não dizem a que velocidade o hardware consegue executá-la (Ma et al., 2018). Fatores que ajudam a explicar o resultado:

1. **Convoluções separáveis em profundidade têm baixa intensidade aritmética.** Elas fazem poucas operações para cada byte lido da memória, então o tempo é limitado pelo acesso à memória e não pelo cálculo. As convoluções densas da DenseNet121 (1×1 e 3×3) são exatamente o tipo de operação para o qual o cuDNN é mais otimizado. Esse é o argumento central do TCC.
2. **A precisão mista provavelmente amplia a diferença.** Os notebooks usam `mixed_float16`, um detalhe que não aparece no texto do TCC. Na RTX 4050 (*compute capability* 8.9), os Tensor Cores aceleram convoluções densas e multiplicações de matrizes em float16, mas as convoluções em profundidade não se encaixam bem nesse formato de cálculo. Assim, a precisão mista tende a acelerar bem mais a DenseNet121 do que a MobileNetV2. Esta é uma hipótese que precisa ser verificada.
3. **O gargalo está no passo *forward* da CNN.** o maior número de parâmetros treináveis da MobileNetV2 (1,8×) como possível causa do treino mais lento. Os dados sugerem que esse não é o fator principal: a diferença de **latência**, medida sem nenhum cálculo de gradiente, é **maior** (3,2×) do que a diferença de **tempo de treino** (1,9×). Se o custo dos gradientes fosse o principal fator, aconteceria o contrário. A razão menor no treino é coerente com uma parcela de tempo igual para os dois modelos (leitura do cache, aumento de dados, Bi-LSTM e camadas densas), que "dilui" a diferença.

**Implicação prática:** o "modelo leve" depende do hardware. Em uma GPU NVIDIA moderna, a DenseNet121 + Bi-LSTM ofereceu o melhor equilíbrio. Em CPU, celular ou dispositivo embarcado, a MobileNetV2 continua sendo a candidata natural: tem 2,8× menos parâmetros, ocupa 2,8× menos espaço e faz 8,6× menos operações. Esse cenário, porém, não foi medido neste trabalho.

### 6.3 O ajuste fino assimétrico é uma variável de confusão

Liberar "as 40 últimas camadas" do Keras parece uma regra igual para as duas redes, mas na prática não é:

| | Pesos da CNN | Pesos da CNN treináveis | Fração |
|---|:---:|:---:|:---:|
| MobileNetV2 | 2.257.984 | 1.663.360 | **73,7%** |
| DenseNet121 | 7.037.504 | 815.104 | **11,6%** |

Isso acontece porque a MobileNetV2 concentra a maior parte dos pesos nos últimos blocos (até 960 canais na expansão, mais a convolução final de 1.280 canais), enquanto na DenseNet121 as 40 últimas camadas cobrem só o final do último bloco denso. Assim, a comparação mistura duas variáveis: **a arquitetura** e **o regime de ajuste fino**. Consequências:

- A **maior oscilação** da MobileNetV2 na validação é compatível com ajustar ~74% da CNN usando apenas 1.360 vídeos. A rede fica mais sensível à variação entre lotes e se afasta mais dos pesos da ImageNet. Com 88% dos pesos congelados, a DenseNet121 preserva mais do que aprendeu antes. Salvar os pesos da melhor época evitou que o modelo final fosse escolhido em uma época de queda.
- Uma comparação mais controlada liberaria a **mesma fração de parâmetros** ou um **número equivalente de blocos** nas duas redes, e teria como referência os dois modelos com a CNN **inteiramente congelada**.

### 6.4 Do teste balanceado à operação real

O teste tem 50% de vídeos violentos. Em uma câmera real, a violência é rara, e isso muda bastante a interpretação da precisão. Com o recall (96,7%) e a taxa de falsos positivos medidos (MobileNetV2: 4/150 = 2,7%; DenseNet121: 3/150 = 2,0%), a probabilidade de um alerta ser verdadeiro (valor preditivo positivo) seria:

| Proporção de vídeos violentos | MobileNetV2 | DenseNet121 | Alarmes falsos por alarme verdadeiro |
|:---:|:---:|:---:|:---:|
| 50% (teste do TCC) | 97% | 98% | ~0,02 – 0,03 |
| 10% | 80% | 84% | ~0,2 – 0,25 |
| 5% | 66% | 72% | ~0,4 – 0,5 |
| 1% | 27% | 33% | **~2 – 3** |

Em monitoramento contínuo, analisando janelas de 5 s, uma câmera gera 720 janelas por hora. Com a taxa de falsos positivos medida, isso daria cerca de **14 (DenseNet121) a 19 (MobileNetV2) alarmes falsos por hora por câmera** em cenas sem violência, supondo que a taxa medida no RLVS se mantenha em gravações reais. As taxas de falsos positivos vêm de apenas 3 e 4 erros, então são incertas: os intervalos de 95% vão de 0,7% a 5,7% (DenseNet121) e de 1,0% a 6,7% (MobileNetV2).

Isso não diminui o resultado, mas indica o que falta para levar o sistema à prática:

- **Ajustar o limiar** de decisão (hoje 0,5) na curva de precisão e recall do conjunto de validação, conforme o custo de cada tipo de erro.
- **Suavização temporal**, como só emitir o alerta após *k* janelas consecutivas positivas.
- Manter o modelo como **triagem para um operador humano**, não como decisão final.

### 6.5 Comparação com a literatura

Soliman et al. (2019), criadores do RLVS, obtiveram **88,2%** de acurácia com VGG-16 + LSTM. Os dois modelos deste trabalho ficaram em torno de **97%**. A comparação é apenas indicativa, porque as divisões de dados e os protocolos de avaliação são diferentes. Ainda assim, ela sugere que redes pré-treinadas mais modernas, a Bi-LSTM e o aumento de dados aplicado por vídeo contribuem para o resultado. Os trabalhos avaliados em Hockey Fights, Movies e Violent Flows (Sudhakaran e Lanz, 2017; Halder e Chatterjee, 2020) usam outros datasets e não podem ser comparados diretamente.

### 6.6 Conclusão

| Cenário | Recomendação |
|---|---|
| Servidor ou PC com GPU NVIDIA | **DenseNet121 + Bi-LSTM**: mesma acurácia, ~2× mais rápida no treino e ~3× na inferência |
| CPU, celular, câmera inteligente, sistema embarcado | **MobileNetV2 + Bi-LSTM**: 2,8× menor e 8,6× menos operações (o ganho de velocidade precisa ser medido no dispositivo) |
| Escolha guiada só por desempenho preditivo | Indiferente no RLVS: a diferença observada não é estatisticamente significativa |

---

## 7. Limitações e trabalhos futuros

**Limitações**

- **Uma única execução por modelo** (semente 42). Além disso, o treino em GPU com precisão mista não é totalmente determinístico, então repetir o experimento pode mudar alguns vídeos de lugar.
- **Um único dataset.** Não foi avaliada a generalização para outros dados, como o RWF-2000 (Cheng, Cai e Li, 2021), feito com câmeras de vigilância. Ullah et al. (2023) observam que modelos com alta acurácia em um dataset costumam perder desempenho em outro.
- **Possível sobreposição de origem.** Como os vídeos foram coletados do YouTube, pode haver trechos de uma mesma gravação em conjuntos diferentes. Isso não foi verificado. Uma checagem de quase-duplicatas tornaria a estimativa de desempenho mais conservadora.
- **Hardware único.** O custo foi medido apenas em uma GPU de notebook, sem testes em CPU ou em dispositivos embarcados, justamente o cenário para o qual a MobileNetV2 foi projetada.
- **Latência parcial.** A latência medida não inclui a decodificação do vídeo nem o redimensionamento dos quadros.
- **Resolução de 112×112**, metade da usada no pré-treino da ImageNet e sem preservar a proporção do quadro.
- **Limite de 50 épocas.** A perda de validação ainda caía no fim do treino, e as melhores épocas foram a 42 e a 47. Mais épocas poderiam alterar levemente os resultados.
- **Classificação por clipe.** Os 16 quadros são espalhados pelo vídeo inteiro, então a escala temporal depende da duração do vídeo. Para uso contínuo, é preciso trabalhar com janelas de tamanho fixo (o `testar_modelo.py` faz isso com `--janela`).

**Trabalhos futuros**

1. Repetir o treino com 5 ou mais sementes e relatar média ± desvio padrão. O `custo_computacional.comparar_modelos` já agrega automaticamente todas as pastas `execucao_seed*`.
2. Comparar os modelos com o teste de McNemar usando as predições por vídeo (`testar_modelo.py --mcnemar`).
3. Fazer um estudo de ablação: float32 × `mixed_float16`; mesma fração de parâmetros liberados nas duas redes; CNN congelada.
4. Avaliar em outros datasets (RWF-2000, Hockey Fights) e entre datasets (treinar em um, testar em outro).
5. Medir a latência em CPU e em dispositivos embarcados, inclusive com conversão para TensorFlow Lite e quantização INT8.
6. Testar a resolução de 224×224: os picos de VRAM medidos (< 1 GB de 6 GB) indicam que há folga, talvez com lote menor.
7. Ajustar o limiar de decisão e usar suavização temporal para controlar os alarmes falsos em vídeos contínuos.

---

## 8. Tutorial de teste

Este tutorial cobre, nesta ordem: o teste rápido de um vídeo com o modelo já treinado (sem baixar o dataset), a reprodução da avaliação nos 300 vídeos de teste e o retreinamento completo dos dois modelos.

### Requisitos

| Item | Observação |
|---|---|
| Python **3.10** | O ambiente original usou 3.10.11. O TensorFlow 2.10 não tem versão para Python 3.11 ou mais novo |
| GPU NVIDIA (recomendado) | Para usar a GPU com o TensorFlow 2.10: CUDA 11.2 e cuDNN 8.1. O TF 2.10 é a última versão com suporte nativo a GPU no Windows. Sem GPU, tudo roda na CPU, mas o treino fica bem mais lento |
| Espaço em disco | Alguns GB: o dataset, mais ~1,1 GB de cache de quadros por notebook |
| Conta no Kaggle | Apenas para baixar o dataset automaticamente (passo 3) |

### Passo 1 — Clonar o repositório e criar o ambiente

```bash
git clone https://github.com/CiroKyushima/Comparativo_CNN_Hibrida.git
cd Comparativo_CNN_Hibrida
```

**Windows (PowerShell):**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
grep -v pywinpty requirements.txt > requirements-linux.txt   # pywinpty só existe para Windows
pip install -r requirements-linux.txt
```

Verifique se o TensorFlow encontrou a GPU:

```bash
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```

A saída esperada é `2.10.0 [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]`. Se aparecer `[]`, o TensorFlow vai usar a CPU. Para usar a GPU no Windows, o guia oficial do TensorFlow 2.10 instala as bibliotecas com `conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0`.

### Passo 2 — Teste rápido: classificar um vídeo com o modelo treinado

O modelo da MobileNetV2 + Bi-LSTM já está no repositório (`MobileNetV2/resultados/MobileNetV2_BiLSTM.keras`), então este teste **não precisa do dataset**.

```bash
python testar_modelo.py --video caminho/do/seu_video.mp4
```

Exemplo de saída (os valores dependem do vídeo):

```text
TensorFlow 2.10.0 | GPU: sim
Carregando MobileNetV2/resultados/MobileNetV2_BiLSTM.keras ...

Vídeo ........... seu_video.mp4
P(Violence) ..... 0.9312
P(NonViolence) .. 0.0688
Classe prevista . Violence (limiar 0.5)
```

O modelo foi treinado com clipes de **~5 segundos**: os 16 quadros são espalhados por todo o vídeo. Para um vídeo longo, como uma gravação de câmera, use janelas:

```bash
python testar_modelo.py --video gravacao_camera.mp4 --janela 5
```

Exemplo de saída:

```text
gravacao_camera.mp4 | 30.0 FPS | janelas de 5 s | limiar 0.5
  Início      Fim  P(Violence)  Classe
    0.0s     5.0s        0.041  NonViolence
    5.0s    10.0s        0.876  Violence  <-- alerta
   ...
```

Opções úteis:

| Opção | Efeito |
|---|---|
| `--modelo CAMINHO.keras` | Usa outro modelo (por exemplo, a DenseNet121 depois de treinada) |
| `--limiar 0.3` | Muda o limiar de P(Violence). Um valor menor aumenta o recall e também os alarmes falsos |
| `--janela 5` | Divide o vídeo em janelas de N segundos |

> **Sem GPU?** O script detecta a ausência de GPU e converte o modelo de `mixed_float16` para float32 antes de rodar. As probabilidades mudam menos de 0,001, e a inferência na CPU fica ~7× mais rápida.

### Passo 3 — Obter o dataset RLVS

**Opção A — automática (pelo notebook).** Crie um token da API em *Kaggle → Settings → API → Create New Token* e salve o `kaggle.json` em:

- Windows: `C:\Users\<seu_usuario>\.kaggle\kaggle.json`
- Linux: `~/.kaggle/kaggle.json` (depois, `chmod 600 ~/.kaggle/kaggle.json`)

Na primeira execução, a célula **3. Download do dataset** do notebook baixa o dataset e organiza as pastas sozinha.

**Opção B — manual.** Baixe o zip na [página do dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset), extraia e mova as pastas `NonViolence/` e `Violence/` para:

```text
Comparativo_CNN_Hibrida/
└── videos/
    └── treino/
        ├── NonViolence/   (NV_1.mp4 ... NV_1000.mp4)
        └── Violence/      (V_1.mp4 ... V_1000.mp4)
```

### Passo 4 — Reproduzir a avaliação nos 300 vídeos de teste

Com o dataset no lugar, o comando abaixo refaz a avaliação do TCC usando os mesmos 300 vídeos listados em `divisao_dados.json`, sem treinar nada:

```bash
python testar_modelo.py --conjunto-teste
```

Saída esperada com o modelo da MobileNetV2:

```text
Conjunto de teste: 300 vídeos | classe positiva: Violence | limiar 0.5
VP = 145 | FN = 5 | FP = 4 | VN = 146
Acurácia .............. 0.9700
Precisão (Violence) ... 0.9732
Recall (Violence) ..... 0.9667
F1 (Violence) ......... 0.9699
Esperado (resultados.json): VP = 145 | FN = 5 | FP = 4 | VN = 146 | acurácia 0.9700
Predições por vídeo salvas em predicoes_teste_MobileNetV2_BiLSTM.csv
```

O resultado deve coincidir com o do TCC ou ficar a poucos vídeos dele. A extração de quadros pode variar com a versão do OpenCV/FFmpeg e, na CPU, o modelo roda em float32. O CSV gerado guarda a probabilidade de cada vídeo e é usado no passo 6.

Para ver o efeito do limiar sobre o recall, rode de novo com outro valor:

```bash
python testar_modelo.py --conjunto-teste --limiar 0.3 --saida predicoes_limiar_03.csv
```

### Passo 5 — Treinar e avaliar os dois modelos

1. Abra o Jupyter **na raiz do repositório**:

   ```bash
   jupyter lab
   ```

2. Abra `MobileNetV2/MobileNetV2_BiLSTM.ipynb` e execute todas as células (*Run → Run All Cells*). O notebook precisa rodar **a partir da própria pasta**, que é o padrão do Jupyter, porque ele procura `custo_computacional.py` e `divisao_dados.json` na pasta acima.
3. Repita com `DenseNet121/DenseNet121_BiLSTM.ipynb`.

Para executar sem abrir a interface:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 MobileNetV2/MobileNetV2_BiLSTM.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 DenseNet121/DenseNet121_BiLSTM.ipynb
```

**O que cada notebook faz e gera:**

| Etapa (seção do notebook) | Saída |
|---|---|
| 3. Download do dataset | `videos/treino/NonViolence/` e `videos/treino/Violence/` |
| 4. Extração dos quadros | `<modelo>/dados/frames_uint8.npy` (~1,1 GB) e `info_dados.json` |
| 5. Divisão dos dados | Lê `divisao_dados.json` e imprime a tabela da divisão com o identificador `195ac1bfd3` |
| 7. Treinamento | `<modelo>/resultados/execucao_seed42/melhores_pesos.weights.h5` e `<NOME>.keras` |
| 7.1 Curvas de aprendizado | `curvas_aprendizado.png` |
| 8. Custo computacional | Relatório no console e `custo_treinamento.png` |
| 9. Avaliação no teste | Matriz de confusão, métricas e `resultados.json` |
| 10. Comparação | `comparacao_custo.png` na raiz, quando os dois modelos já tiverem rodado |

Tempo de referência na RTX 4050 Laptop: ~26 min para a MobileNetV2 e ~14 min para a DenseNet121 (50 épocas), mais a extração de quadros na primeira execução.

---

## 9. Referências principais

- CHENG, M.; CAI, K.; LI, M. RWF-2000: an open large scale video database for violence detection. *ICPR*, 2021.
- DONAHUE, J. et al. Long-term recurrent convolutional networks for visual recognition and description. *CVPR*, 2015.
- HALDER, R.; CHATTERJEE, R. CNN-BiLSTM model for violence detection in smart surveillance. *SN Computer Science*, v. 1, n. 4, 2020.
- HOCHREITER, S.; SCHMIDHUBER, J. Long short-term memory. *Neural Computation*, v. 9, n. 8, 1997.
- HUANG, G. et al. Densely connected convolutional networks. *CVPR*, 2017.
- MA, N. et al. ShuffleNet V2: practical guidelines for efficient CNN architecture design. *ECCV*, 2018.
- SANDLER, M. et al. MobileNetV2: inverted residuals and linear bottlenecks. *CVPR*, 2018.
- SCHUSTER, M.; PALIWAL, K. K. Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, v. 45, n. 11, 1997.
- SOLIMAN, M. M. et al. Violence recognition from videos using deep learning techniques. *ICICIS*, 2019.
- SUDHAKARAN, S.; LANZ, O. Learning to detect violent videos using convolutional long short-term memory. *AVSS*, 2017.
- ULLAH, F. U. M. et al. A comprehensive review on vision-based violence detection in surveillance videos. *ACM Computing Surveys*, v. 55, n. 10, 2023.

A lista completa está no texto do TCC.
