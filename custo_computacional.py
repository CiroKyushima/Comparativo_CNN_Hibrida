import gc
import os
import time

import numpy as np
import psutil
import tensorflow as tf

MB = 1024 ** 2


def br(x, casas=4):
    """Número no formato brasileiro (1.234,5678)."""
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def preparar_sessao(semente=42):
    """Limpa a sessão do Keras e fixa as sementes (Python, NumPy e TensorFlow)."""
    tf.keras.backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(semente)


def _gpu():
    return "GPU:0" if tf.config.list_physical_devices("GPU") else None


def _resetar_vram():
    if _gpu():
        try:
            tf.config.experimental.reset_memory_stats(_gpu())
        except Exception:
            pass


def _vram_pico_mb():
    """Pico de memória do alocador do TensorFlow na GPU desde o último reset (MB)."""
    if _gpu():
        try:
            return tf.config.experimental.get_memory_info(_gpu())["peak"] / MB
        except Exception:
            pass
    return None


# =============================================================================
# Callback de treinamento: tempo, pico de RAM e pico de VRAM de cada época
# =============================================================================
class MonitorCusto(tf.keras.callbacks.Callback):

    def on_train_begin(self, logs=None):
        self._processo = psutil.Process(os.getpid())
        self.tempos_epoca, self.ram_epoca_mb, self.vram_epoca_mb = [], [], []
        self._t0 = time.perf_counter()

    def on_epoch_begin(self, epoch, logs=None):
        self._ram = 0.0
        _resetar_vram()
        self._t_epoca = time.perf_counter()

    def _amostrar_ram(self):
        self._ram = max(self._ram, self._processo.memory_info().rss / MB)

    def on_train_batch_end(self, batch, logs=None):
        self._amostrar_ram()

    def on_test_batch_end(self, batch, logs=None):      # lotes de validação
        self._amostrar_ram()

    def on_epoch_end(self, epoch, logs=None):
        self.tempos_epoca.append(time.perf_counter() - self._t_epoca)
        self._amostrar_ram()
        self.ram_epoca_mb.append(self._ram)
        self.vram_epoca_mb.append(_vram_pico_mb())

    def on_train_end(self, logs=None):
        self.tempo_total_s = time.perf_counter() - self._t0

    @property
    def tempo_medio_epoca_s(self):
        """Média sem a 1a época (que inclui a compilação do grafo)."""
        t = self.tempos_epoca[1:] or self.tempos_epoca
        return float(np.mean(t))

    @property
    def ram_pico_mb(self):
        return max(self.ram_epoca_mb)

    @property
    def vram_pico_mb(self):
        v = [x for x in self.vram_epoca_mb if x is not None]
        return max(v) if v else None


# =============================================================================
# FLOPs e latência
# =============================================================================
def _flops_grafo(modelo, forma_entrada):
    """FLOPs de um forward pass pelo profiler do TensorFlow (grafo congelado)."""
    from tensorflow.python.framework.convert_to_constants import \
        convert_variables_to_constants_v2_as_graph

    fn = tf.function(lambda x: modelo(x, training=False))
    _, graph_def = convert_variables_to_constants_v2_as_graph(
        fn.get_concrete_function(tf.TensorSpec(forma_entrada, tf.float32)))
    nivel_log = tf.get_logger().level
    tf.get_logger().setLevel("ERROR")      # esconde avisos de depreciação do profiler
    try:
        with tf.Graph().as_default() as g:
            tf.graph_util.import_graph_def(graph_def, name="")
            opcoes = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            opcoes["output"] = "none"
            perfil = tf.compat.v1.profiler.profile(graph=g, run_meta=tf.compat.v1.RunMetadata(),
                                                   cmd="op", options=opcoes)
    finally:
        tf.get_logger().setLevel(nivel_log)
    return int(perfil.total_float_ops)


def calcular_gflops(model):
    """GFLOPs para classificar UM vídeo (1 MAC = 2 FLOPs).
    CNN: profiler em 1 frame x nº de frames. Bi-LSTM e densas: contagem analítica
    (o profiler não conta o kernel cuDNN da LSTM). Pooling e normalização são desprezados."""
    total = 0
    for camada in model.layers:
        nome, ent = camada.__class__.__name__, camada.input_shape
        if nome == "TimeDistributed" and hasattr(camada.layer, "layers"):
            total += ent[1] * _flops_grafo(camada.layer, (1,) + tuple(ent[2:]))
        elif nome == "Bidirectional":          # 4 portas x 2 direções, por passo de tempo
            u = camada.forward_layer.units
            total += 2 * ent[1] * (2 * 4 * u * (ent[-1] + u) + 4 * u)
        elif nome == "Dense":
            total += 2 * ent[-1] * camada.units + camada.units
    return total / 1e9


def medir_latencia_ms(model, x_exemplo, n_aquecimento=10, n_repeticoes=50):
    """Mediana do tempo (ms) para classificar 1 vídeo já pré-processado (lote 1),
    incluindo a cópia RAM -> dispositivo e a volta do resultado."""
    x = np.ascontiguousarray(np.asarray(x_exemplo, dtype=np.float32)[:1])
    inferir = tf.function(lambda v: model(v, training=False))
    for _ in range(n_aquecimento):
        inferir(x).numpy()
    tempos = []
    for _ in range(n_repeticoes):
        t = time.perf_counter()
        inferir(x).numpy()
        tempos.append(time.perf_counter() - t)
    return float(np.median(tempos) * 1000)


# =============================================================================
# Relatório
# =============================================================================
def relatorio_custo(nome_modelo, model, monitor, x_exemplo, arquivo_modelo):
    """Calcula, imprime e retorna (dict) o custo computacional do modelo."""
    treinaveis = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    r = {
        "parametros_total": int(model.count_params()),
        "parametros_treinaveis": treinaveis,
        "gflops_por_video": calcular_gflops(model),
        "epocas": len(monitor.tempos_epoca),
        "tempo_treino_min": monitor.tempo_total_s / 60,
        "tempo_medio_epoca_s": monitor.tempo_medio_epoca_s,
        "vram_pico_mb": monitor.vram_pico_mb,
        "ram_pico_mb": monitor.ram_pico_mb,
        "latencia_ms_por_video": medir_latencia_ms(model, x_exemplo),
        "tamanho_modelo_mb": os.path.getsize(arquivo_modelo) / MB,
        "por_epoca": {"tempo_s": monitor.tempos_epoca, "ram_mb": monitor.ram_epoca_mb,
                      "vram_mb": monitor.vram_epoca_mb},
    }
    vram ="n/d (sem GPU)" if r["vram_pico_mb"] is None else f"{br(r['vram_pico_mb'], 0)} MB"
    print("=" * 56)
    print(f"CUSTO COMPUTACIONAL – {nome_modelo}")
    print("=" * 56)
    print(f"Parâmetros (total / treináveis) .. {br(r['parametros_total'], 0)} / {br(treinaveis, 0)}")
    print(f"FLOPs por vídeo .................. {br(r['gflops_por_video'], 2)} GFLOPs")
    print(f"Tempo de treino .................. {br(r['tempo_treino_min'], 2)} min "
          f"({r['epocas']} épocas, {br(r['tempo_medio_epoca_s'], 1)} s/época)")
    print(f"Pico de VRAM (TensorFlow) ........ {vram}")
    print(f"Pico de RAM do processo .......... {br(r['ram_pico_mb'], 0)} MB")
    print(f"Latência de inferência ........... {br(r['latencia_ms_por_video'], 1)} ms/vídeo")
    print(f"Tamanho do modelo ................ {br(r['tamanho_modelo_mb'], 1)} MB")
    print("=" * 56)
    return r


# =============================================================================
# Comparação entre os modelos
# =============================================================================
CORES_MODELOS = {"MobileNetV2 + Bi-LSTM": "#2a78d6", "DenseNet121 + Bi-LSTM": "#eb6834"}


def comparar_modelos(raiz, arquivo_saida=None):
    """Barras com a média (± desvio entre sementes) de cada métrica de custo, lidas de
    raiz/*/resultados/execucao_seed*/resultados.json. Só desenha com os dois modelos."""
    import glob
    import json
    import matplotlib.pyplot as plt

    execucoes = {}
    for arq in sorted(glob.glob(os.path.join(raiz, "*", "resultados", "execucao_seed*", "resultados.json"))):
        with open(arq, encoding="utf-8") as f:
            r = json.load(f)
        execucoes.setdefault(r["modelo"], []).append({**r["custo"], "acuracia": r["acuracia"]})
    if len(execucoes) < 2:
        print("A comparação aparece depois de rodar os dois notebooks. Modelos com resultados:",
              ", ".join(execucoes) or "nenhum")
        return None

    nomes = sorted(execucoes, key=lambda n: (n not in CORES_MODELOS, list(CORES_MODELOS).index(n)
                                             if n in CORES_MODELOS else 0, n))
    cores = [CORES_MODELOS.get(n, "#5f5e5a") for n in nomes]
    rotulos = [f"{n.replace(' + Bi-LSTM', '')}\n({len(execucoes[n])} exec.)" for n in nomes]
    paineis = [("parametros_total", "Parâmetros (milhões)", 1e-6, 2),
               ("gflops_por_video", "FLOPs por vídeo (GFLOPs)", 1, 2),
               ("tamanho_modelo_mb", "Tamanho do modelo (MB)", 1, 1),
               ("tempo_treino_min", "Tempo de treino (min)", 1, 1),
               ("tempo_medio_epoca_s", "Tempo por época (s)", 1, 1),
               ("latencia_ms_por_video", "Latência de inferência (ms/vídeo)", 1, 1),
               ("vram_pico_mb", "Pico de VRAM – TensorFlow (MB)", 1, 0),
               ("ram_pico_mb", "Pico de RAM do processo (MB)", 1, 0),
               ("acuracia", "Acurácia no teste (%)", 100, 1)]

    x = np.arange(len(nomes))
    fig, eixos = plt.subplots(3, 3, figsize=(12, 9.5))
    for ax, (chave, titulo, escala, casas) in zip(eixos.ravel(), paineis):
        medias, desvios = [], []
        for n in nomes:
            v = [e[chave] * escala for e in execucoes[n] if e.get(chave) is not None]
            medias.append(float(np.mean(v)) if v else np.nan)
            desvios.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        ax.set_title(titulo, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(rotulos, fontsize=9)
        ax.set_xlim(-0.6, len(nomes) - 0.4)
        ax.grid(axis="x", visible=False)
        if np.all(np.isnan(medias)):       
            ax.set_yticks([])
            ax.text(0.5, 0.5, "n/d (sem GPU)", transform=ax.transAxes, ha="center", color="#5f5e5a")
            continue
        ax.bar(x, np.nan_to_num(medias), width=0.55, color=cores)
        com_desvio = [i for i, d in enumerate(desvios) if d > 0]    
        if com_desvio:
            ax.errorbar(x[com_desvio], np.array(medias)[com_desvio], yerr=np.array(desvios)[com_desvio],
                        fmt="none", ecolor="#5f5e5a", elinewidth=1, capsize=4)
        for xi, m, d in zip(x, medias, desvios):
            if not np.isnan(m):
                ax.annotate(br(m, casas), (xi, m + d), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, color="#1f1f1e")
        ax.margins(y=0.18)
    fig.suptitle("Custo computacional – média ± desvio padrão entre as sementes")
    fig.tight_layout()
    if arquivo_saida:
        fig.savefig(arquivo_saida, dpi=300, bbox_inches="tight")
    plt.show()
    return execucoes
