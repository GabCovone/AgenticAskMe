import os
import functools
import warnings
import logging

# Disattiva tutti i warning di deprecazione e runtime (incluso datetime.utcnow() di jupyter_client su Python 3.13)
warnings.filterwarnings("ignore")
logging.captureWarnings(True)
logging.getLogger("py.warnings").setLevel(logging.ERROR)

import importlib
from typing import TypedDict, List, Literal, Optional
from langgraph.graph import StateGraph, START, END
import state as _state_mod
importlib.reload(_state_mod)
from state import GraphState

# --- CONFIGURAZIONE CENTRALE DEL MODELLO ---
# Modello predefinito: Mistral-Nemo-Instruct (12B Q5_K_M) per ragionamento avanzato,
# oppure Gemma-2-9B-it (come citato nel README per hardware con VRAM limitata).
DEFAULT_REPO_ID = os.getenv("LLM_REPO_ID", "bartowski/Mistral-Nemo-Instruct-2407-GGUF")
DEFAULT_FILENAME = os.getenv("LLM_FILENAME", "Mistral-Nemo-Instruct-2407-Q5_K_M.gguf")
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIR = os.getenv("LLM_LOCAL_DIR", os.path.join(REPO_ROOT, "models"))
LOCAL_PATH = os.path.join(LOCAL_DIR, DEFAULT_FILENAME)

# Temperatura impostata a 0.1 per massimizzare coerenza fattuale e stabilità JSON GBNF su 12B
DEFAULT_TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))

_cached_llm = None

def _preload_cuda_libraries():
    """
    Risolve il problema di linking dinamico su Linux / Google Colab (libcuda.so.1 / libcudart.so.12 / libcublas.so.12)
    precaricando le librerie condivise del driver e di runtime nella tabella globale con ctypes.RTLD_GLOBAL.
    """
    import sys
    if not sys.platform.startswith("linux"):
        return

    import os, glob, ctypes

    search_dirs = [
        "/usr/lib64-nvidia",
        "/usr/local/cuda/compat",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-13/lib64",
        "/usr/local/cuda-13/compat",
        "/usr/local/cuda-12/lib64",
        "/usr/local/cuda-12/compat",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu/nvidia",
        "/usr/lib64",
        "/usr/local/cuda/lib64/stubs",
    ]

    # 1. Pacchetti Python nvidia.* installati con pip
    for pkg in ["nvidia.cuda_runtime", "nvidia.cublas", "nvidia.cuda_nvrtc", "nvidia.cuda_cupti"]:
        try:
            mod = __import__(pkg, fromlist=["__path__"])
            p = os.path.join(mod.__path__[0], "lib")
            if os.path.isdir(p) and p not in search_dirs:
                search_dirs.append(p)
        except Exception:
            pass

    # 2. Percorsi standard CUDA e driver di Linux / Google Colab
    search_dirs.extend(glob.glob("/usr/lib64-nvidia*"))
    search_dirs.extend(glob.glob("/usr/local/cuda*/lib64"))
    search_dirs.extend(glob.glob("/usr/local/cuda*/compat"))
    search_dirs.extend(glob.glob("/usr/lib/x86_64-linux-gnu/nvidia*"))

    # Crea un symlink di compatibilità in /tmp/cuda_compat se esiste libcuda.so ma non libcuda.so.1
    compat_dir = "/tmp/cuda_compat"
    try:
        os.makedirs(compat_dir, exist_ok=True)
        if compat_dir not in search_dirs:
            search_dirs.insert(0, compat_dir)
        libcuda_target = os.path.join(compat_dir, "libcuda.so.1")
        if not os.path.exists(libcuda_target):
            for d in search_dirs:
                if not os.path.isdir(d) or d == compat_dir:
                    continue
                candidates = glob.glob(os.path.join(d, "libcuda.so*"))
                real_cands = [c for c in candidates if os.path.exists(os.path.realpath(c))]
                if real_cands:
                    try:
                        os.symlink(real_cands[0], libcuda_target)
                        break
                    except Exception:
                        pass
    except Exception:
        pass

    # Aggiorna anche os.environ['LD_LIBRARY_PATH'] con tutti i percorsi validi trovati
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    valid_dirs = [os.path.abspath(d) for d in search_dirs if os.path.isdir(d)]
    new_parts = [d for d in valid_dirs if d not in existing_ld.split(":")]
    if new_parts:
        os.environ["LD_LIBRARY_PATH"] = ":".join(new_parts) + (":" + existing_ld if existing_ld else "")

    # Carica solo la famiglia CUDA coerente (evita di caricare sia .so.13 sia .so.12 nello stesso spazio globale)
    has_cu13 = any(os.path.exists(os.path.join(d, "libcudart.so.13")) for d in valid_dirs)
    cuda_major = "13" if has_cu13 else "12"
    targets = [
        "libcuda.so.1",
        "libcuda.so",
        f"libcublasLt.so.{cuda_major}",
        "libcublasLt.so",
        f"libcublas.so.{cuda_major}",
        "libcublas.so",
        f"libcudart.so.{cuda_major}",
        "libcudart.so",
        "libnvidia-ml.so.1",
        "libnvidia-ml.so",
    ]
    loaded = []
    for d in valid_dirs:
        for target in targets:
            fpath = os.path.join(d, target)
            if os.path.exists(fpath) and target not in loaded:
                try:
                    ctypes.CDLL(fpath, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(target)
                except Exception:
                    pass

    if loaded:
        print(f"[INIT] Librerie CUDA precaricate con successo: {', '.join(loaded)}")
    elif sys.platform.startswith("linux"):
        print("[INIT WARNING] Nessuna libreria driver CUDA (libcuda.so.1) trovata. Se sei su Google Colab, assicurati che il tipo di runtime sia impostato su 'T4 GPU' (Runtime -> Cambia tipo di runtime).")

_llama_server_proc = None


class LlamaServerChatClient:
    """
    Client HTTP thread-safe (zero dipendenze esterne) per `llama-server` di llama.cpp
    con supporto nativo a Continuous Batching (`-cb -np N`), Prefix Caching e
    JSON Schema GBNF (`response_format`). Compatibile con `.invoke(...)` di LangChain.
    """
    is_thread_safe_http = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = 512,
        repeat_penalty: float = 1.05,
        timeout: int = 180,
    ):
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.repeat_penalty = repeat_penalty
        self.timeout = timeout

    def _to_openai_messages(self, messages) -> List[dict]:
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
        out = []
        for m in messages:
            if isinstance(m, dict):
                out.append(m)
            elif isinstance(m, SystemMessage):
                out.append({"role": "system", "content": str(m.content)})
            elif isinstance(m, HumanMessage):
                out.append({"role": "user", "content": str(m.content)})
            elif isinstance(m, AIMessage):
                out.append({"role": "assistant", "content": str(m.content)})
            elif isinstance(m, ToolMessage):
                out.append({"role": "user", "content": str(m.content)})
            else:
                out.append({"role": "user", "content": str(getattr(m, "content", m))})
        return out

    def invoke(self, messages, response_format=None, temperature: Optional[float] = None, max_tokens: Optional[int] = None, **kwargs):
        import json
        import urllib.request
        from langchain_core.messages import AIMessage

        payload = {
            "model": "local-gguf",
            "messages": self._to_openai_messages(messages),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "repeat_penalty": self.repeat_penalty,
            "stream": False,
        }
        if response_format:
            if isinstance(response_format, dict) and "schema" in response_format:
                schema = response_format["schema"]
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.get("title", "StructuredOutput"),
                        "strict": True,
                        "schema": schema,
                    },
                }
            else:
                payload["response_format"] = response_format

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"].get("content", "") or ""
        return AIMessage(content=content)


def _check_server_health(port: int = 8000, timeout: float = 1.5) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_continuous_batching_active(port: int = 8000) -> bool:
    """Restituisce True solo se `llama-server` risponde davvero su /health."""
    if _check_server_health(port=port):
        return True
    server_url = os.getenv("LLAMA_SERVER_URL", "")
    if server_url and "127.0.0.1" not in server_url and "localhost" not in server_url:
        return True
    return False


def ensure_model_file(model_path: Optional[str] = None) -> str:
    """Trova o scarica da HuggingFace il file GGUF verificandone l'integrità."""
    candidate_paths = [
        model_path,
        LOCAL_PATH,
        os.path.join(REPO_ROOT, "models", DEFAULT_FILENAME),
        os.path.join(os.getcwd(), "models", DEFAULT_FILENAME),
        os.path.join("/content", "models", DEFAULT_FILENAME),
        os.path.join("/content", "AgenticAskMe", "models", DEFAULT_FILENAME),
        f"./models/{DEFAULT_FILENAME}",
    ]

    valid_target_path = None
    MIN_VALID_SIZE = 5 * 1024 * 1024 * 1024  # Almeno 5 GB per Mistral-Nemo-Q5 (~8.7 GB)

    for p in candidate_paths:
        if not p:
            continue
        abs_p = os.path.abspath(p)
        if os.path.exists(abs_p):
            fsize = os.path.getsize(abs_p)
            if fsize >= MIN_VALID_SIZE:
                valid_target_path = abs_p
                break
            else:
                print(f"[INIT WARNING] File modello incompleto o corrotto rilevato in {abs_p} ({fsize / (1024**2):.1f} MB). Rimozione in corso...")
                try:
                    os.remove(abs_p)
                except Exception:
                    pass

    if not valid_target_path:
        from huggingface_hub import hf_hub_download
        print(f"[INIT] Download del modello GGUF ({DEFAULT_FILENAME}) da HuggingFace ({DEFAULT_REPO_ID})...")
        os.makedirs(LOCAL_DIR, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=DEFAULT_REPO_ID,
            filename=DEFAULT_FILENAME,
            local_dir=LOCAL_DIR,
        )
        valid_target_path = os.path.abspath(downloaded)

    return valid_target_path


def _find_or_download_llama_server(server_dir: str = "/content/llama-server") -> str:
    """Individua o scarica i binari precompilati CUDA di `llama-server` (Linux x64)."""
    import glob
    import json
    import shutil
    import tarfile
    import urllib.request

    existing = shutil.which("llama-server")
    if existing:
        return existing

    os.makedirs(server_dir, exist_ok=True)
    for root, _, files in os.walk(server_dir):
        if "llama-server" in files:
            bin_path = os.path.join(root, "llama-server")
            os.chmod(bin_path, 0o755)
            return bin_path

    # Determina gli asset CUDA 12.8 (compatibili con driver NVIDIA >= 570, inclusi Colab L4 CUDA 13.0 e T4 CUDA 12.x)
    fallback_tag = "b13171"
    bin_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{fallback_tag}/llama-{fallback_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    cudart_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{fallback_tag}/cudart-llama-{fallback_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"

    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={"User-Agent": "AgenticAskMeIR/1.0"},
        )
        rels = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
        for rel in rels:
            if not rel.get("tag_name", "").startswith("b"):
                continue
            assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
            bin_match = next((u for n, u in assets.items() if n.startswith("llama-") and "bin-ubuntu-cuda-12.8-x64.tar.gz" in n), None)
            rt_match = next((u for n, u in assets.items() if n.startswith("cudart-llama-") and "bin-ubuntu-cuda-12.8-x64.tar.gz" in n), None)
            if bin_match and rt_match:
                bin_url, cudart_url = bin_match, rt_match
                break
    except Exception:
        pass

    for label, url in [("llama-server CUDA", bin_url), ("cudart CUDA 12.8", cudart_url)]:
        tgz_path = os.path.join(server_dir, os.path.basename(url))
        print(f"[LLAMA-SERVER] Download {label}: {os.path.basename(url)}...")
        urllib.request.urlretrieve(url, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=server_dir)
        try:
            os.remove(tgz_path)
        except Exception:
            pass

    for root, _, files in os.walk(server_dir):
        if "llama-server" in files:
            bin_path = os.path.join(root, "llama-server")
            os.chmod(bin_path, 0o755)
            return bin_path

    raise FileNotFoundError(f"Binario 'llama-server' non trovato in {server_dir} dopo l'estrazione.")


def start_llama_server(
    model_path: Optional[str] = None,
    n_parallel: int = 3,
    n_ctx_total: int = 16384,
    port: int = 8000,
    temperature: float = DEFAULT_TEMPERATURE,
    server_dir: str = "/content/llama-server",
) -> LlamaServerChatClient:
    """
    Avvia `llama-server` nativo in background con Continuous Batching (`-cb -np N`),
    Flash Attention (`-fa on`) e 1 sola copia dei pesi GGUF in VRAM.
    """
    global _cached_llm, _llama_server_proc
    import gc
    import subprocess
    import time

    base_url = f"http://127.0.0.1:{port}/v1"
    if _check_server_health(port=port):
        os.environ["LLAMA_SERVER_URL"] = base_url
        _cached_llm = LlamaServerChatClient(base_url=base_url, temperature=temperature)
        print(f"[LLAMA-SERVER] Server gia' attivo su {base_url} (Continuous Batching pronto!).")
        return _cached_llm

    # Libera eventuale istanza ChatLlamaCpp precedente per non occupare VRAM doppia
    if _cached_llm is not None:
        _cached_llm = None
        gc.collect()

    gguf_path = ensure_model_file(model_path)
    server_bin = _find_or_download_llama_server(server_dir=server_dir)

    # Costruisci LD_LIBRARY_PATH con le librerie estratte da llama-server + driver NVIDIA
    so_dirs = [os.path.dirname(server_bin)]
    for root, _, files in os.walk(server_dir):
        if any(".so" in f for f in files) and root not in so_dirs:
            so_dirs.append(root)
    for d in ("/usr/lib64-nvidia", "/usr/local/cuda/lib64"):
        if os.path.isdir(d) and d not in so_dirs:
            so_dirs.append(d)

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(so_dirs) + (":" + existing_ld if existing_ld else "")

    log_path = os.path.join(REPO_ROOT, "llama_server.log")
    cmd = [
        server_bin,
        "-m", gguf_path,
        "-ngl", "99",
        "-c", str(n_ctx_total),
        "-np", str(n_parallel),
        "-fa", "on",
        "-cb",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"[LLAMA-SERVER] Avvio con Continuous Batching (-np {n_parallel}, -c {n_ctx_total}, -fa on)...")
    log_f = open(log_path, "w", encoding="utf-8")
    _llama_server_proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)

    # Attesa caricamento modello in VRAM (fino a 120s)
    t0 = time.time()
    while time.time() - t0 < 120:
        if _check_server_health(port=port):
            os.environ["LLAMA_SERVER_URL"] = base_url
            _cached_llm = LlamaServerChatClient(base_url=base_url, temperature=temperature)
            print(f"[LLAMA-SERVER] Pronto in {time.time() - t0:.1f}s su {base_url} (slot paralleli: {n_parallel})!")
            return _cached_llm
        if _llama_server_proc.poll() is not None:
            log_f.close()
            tail = ""
            try:
                with open(log_path, encoding="utf-8", errors="replace") as rf:
                    tail = "".join(rf.readlines()[-30:])
            except Exception:
                pass
            raise RuntimeError(f"llama-server terminato prematuramente (exit={_llama_server_proc.returncode}):\n{tail}")
        time.sleep(1.5)

    raise TimeoutError(f"Timeout avvio llama-server (vedi {log_path}).")


def stop_llama_server() -> None:
    """Termina il processo `llama-server` eventualmente avviato in background."""
    global _llama_server_proc, _cached_llm
    if _llama_server_proc is not None:
        try:
            _llama_server_proc.terminate()
            _llama_server_proc.wait(timeout=5)
        except Exception:
            try:
                _llama_server_proc.kill()
            except Exception:
                pass
        _llama_server_proc = None
    os.environ.pop("LLAMA_SERVER_URL", None)
    _cached_llm = None


def get_llama_model(model_path: Optional[str] = None, temperature: float = DEFAULT_TEMPERATURE):
    """
    Inizializza e restituisce un'istanza singleton del modello LLM:
    - Se `llama-server` (Continuous Batching) è attivo (`LLAMA_SERVER_URL` o porta 8000),
      restituisce il client HTTP thread-safe `LlamaServerChatClient`.
    - Altrimenti carica `ChatLlamaCpp` in-process (fallback trasparente).
    """
    global _cached_llm
    if _cached_llm is not None:
        if getattr(_cached_llm, "is_thread_safe_http", False):
            if _check_server_health(port=8000):
                return _cached_llm
            print("[INIT WARNING] llama-server su porta 8000 non risponde piu' (crash o arresto). Rimuovo client stantio...")
            _cached_llm = None
            os.environ.pop("LLAMA_SERVER_URL", None)
        else:
            return _cached_llm

    server_url = os.getenv("LLAMA_SERVER_URL")
    if _check_server_health(port=8000):
        base_url = server_url or "http://127.0.0.1:8000/v1"
        _cached_llm = LlamaServerChatClient(base_url=base_url, temperature=temperature)
        print(f"[INIT] Connesso a llama-server Continuous Batching su {base_url} (temperature={temperature})!")
        return _cached_llm
    if server_url and ("127.0.0.1" in server_url or "localhost" in server_url):
        print(f"[INIT WARNING] LLAMA_SERVER_URL={server_url} impostata ma il server e' spento! Esegui graph.start_llama_server() (Cella 5) prima dei benchmark.")
        os.environ.pop("LLAMA_SERVER_URL", None)
    elif server_url:
        _cached_llm = LlamaServerChatClient(base_url=server_url, temperature=temperature)
        print(f"[INIT] Connesso a llama-server remoto su {server_url} (temperature={temperature})!")
        return _cached_llm

    _preload_cuda_libraries()
    valid_target_path = ensure_model_file(model_path)

    print(f"[INIT] Caricamento del modello GGUF in memoria da {valid_target_path} (temperature={temperature})...")
    try:
        import llama_cpp
        gpu_supported = bool(llama_cpp.llama_supports_gpu_offload())
        print(f"[INIT] llama-cpp-python {getattr(llama_cpp, '__version__', '?')} | GPU offload supportato: {gpu_supported}")
        if not gpu_supported:
            print("[INIT WARNING] ATTENZIONE: llama-cpp-python risulta compilato SOLO CPU (GPU offload = False)!")
            print("[INIT WARNING] Esegui la Cella 1 (wheel precompilato cu130/cu124 con --only-binary) e poi Runtime -> Riavvia sessione.")

        from langchain_community.chat_models import ChatLlamaCpp
        last_error = None
        for gpu_layers, ctx_len in [(-1, 8192), (33, 8192), (0, 4096)]:
            if not gpu_supported and gpu_layers != 0:
                continue
            tier_name = (
                "GPU Completo (n_gpu_layers=-1)" if gpu_layers == -1
                else (f"GPU Parziale (n_gpu_layers={gpu_layers})" if gpu_layers > 0 else "CPU Fallback (n_gpu_layers=0)")
            )
            try:
                _cached_llm = ChatLlamaCpp(
                    model_path=valid_target_path,
                    n_gpu_layers=gpu_layers,
                    n_ctx=ctx_len,
                    temperature=temperature,
                    max_tokens=512,
                    repeat_penalty=1.05,
                    streaming=False,
                    verbose=False
                )
                print(f"[INIT] Modello LLM caricato con successo in modalità: {tier_name} (n_ctx={ctx_len})!")
                return _cached_llm
            except Exception as e_tier:
                last_error = e_tier
                print(f"[INIT WARNING] Tentativo {tier_name} fallito: {e_tier}")

        if last_error:
            err_str = str(last_error)
            if "libcuda.so" in err_str or "libllama.so" in err_str:
                print("\n" + "="*70)
                print("[ERRORE CRITICO: DRIVER GPU NON RILEVATO SU GOOGLE COLAB]")
                print("Llama-cpp non ha trovato 'libcuda.so.1' sul sistema.")
                print("La causa è che la sessione di Google Colab è attualmente impostata su CPU.")
                print("\nCOME RISOLVERE IN 2 CLICK:")
                print("1. Nel menu in alto di Colab clicca su: Runtime -> Cambia tipo di runtime")
                print("2. Sotto 'Acceleratore hardware' seleziona: T4 GPU")
                print("3. Clicca su 'Salva' e riesegui le celle a partire da !nvidia-smi.")
                print("="*70 + "\n")
            raise last_error
    except ImportError as e:
        print(f"[INIT WARNING] llama-cpp-python non disponibile nell'ambiente locale: {e}")
        raise

# Import dei nodi dopo la definizione di GraphState
from Validator import validator_node
from Refiner import refiner_node
from Planner import planner_node

# --- ROUTER CONDIZIONALE ---
def route_after_validator(state: GraphState) -> Literal["refinement_node", "planning_node", "__end__"]:
    """Legge lo stato aggiornato dal validatore e instrada al nodo successivo."""
    next_action = state.get("next_node")
    if next_action == "route_to_refinement":
        return "refinement_node"
    elif next_action == "route_to_planning":
        return "planning_node"
    else:
        return END

# --- COSTRUZIONE DEL GRAFO LANGGRAPH ---
def build_graph(llm_instance=None):
    """
    Costruisce e compila il grafo di orchestrazione LangGraph.
    Se llm_instance non è fornito, richiama get_llama_model().
    """
    shared_llm = llm_instance if llm_instance is not None else get_llama_model()

    workflow = StateGraph(GraphState)

    # Nodi principali con iniezione del modello condiviso
    workflow.add_node("validator_node", functools.partial(validator_node, llm=shared_llm))
    workflow.add_node("refinement_node", functools.partial(refiner_node, llm=shared_llm))
    workflow.add_node("planning_node", functools.partial(planner_node, llm=shared_llm))

    # Punto di ingresso: il flusso inizia sempre dal validatore
    workflow.add_edge(START, "validator_node")

    # Routing condizionale dal validatore
    workflow.add_conditional_edges(
        "validator_node",
        route_after_validator,
        {
            "refinement_node": "refinement_node",
            "planning_node": "planning_node",
            END: END
        }
    )

    # I nodi satellite riportano sempre il controllo al validatore per la chiusura del ciclo
    workflow.add_edge("refinement_node", "validator_node")
    workflow.add_edge("planning_node", "validator_node")

    app = workflow.compile()
    return app

if __name__ == "__main__":
    print("Modulo graph.py verificato. Eseguire notebook.ipynb o Dashboard.py per avviare il sistema.")
