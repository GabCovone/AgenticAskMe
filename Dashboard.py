import io
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import graph
import history_db
import local_kb
import Planner

# =============================================================================
# CONFIGURAZIONE PAGINA & PERCORSI
# =============================================================================
st.set_page_config(
    page_title="Agentic IR Multi-Agent Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BENCH_DB_PATH = os.path.join(REPO_ROOT, "benchmark_results", "agentic_history.db")
ROOT_DB_PATH = history_db.DB_PATH
CHARTS_DIR = os.path.join(REPO_ROOT, "benchmark_results", "charts")


# =============================================================================
# UTILITY: LIVE STDOUT STREAMING + PARSING MESSAGGI AGENTI
# =============================================================================
class LiveStdoutTee(io.TextIOBase):
    """
    Intercetta sys.stdout durante l'esecuzione di un nodo LangGraph,
    mantenendo l'output sul terminale originale e notificando un callback
    Streamlit in tempo reale per mostrare i pensieri/messaggi del modello.
    """

    def __init__(self, orig_stdout: Any, on_update: Optional[Callable[[str], None]] = None):
        self._orig = orig_stdout
        self._buf = io.StringIO()
        self._on_update = on_update
        self._last_flush = 0.0

    def write(self, s: str) -> int:
        if not s:
            return 0
        try:
            self._orig.write(s)
        except Exception:
            pass
        self._buf.write(s)
        now = time.time()
        if self._on_update and ("\n" in s or (now - self._last_flush) > 0.15):
            self._last_flush = now
            try:
                self._on_update(self._buf.getvalue())
            except Exception:
                pass
        return len(s)

    def flush(self) -> None:
        try:
            self._orig.flush()
        except Exception:
            pass

    def getvalue(self) -> str:
        return self._buf.getvalue()

    def reset_buffer(self) -> str:
        content = self._buf.getvalue()
        self._buf = io.StringIO()
        return content


def parse_json_list(raw: Any) -> List[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            val = json.loads(raw)
            return val if isinstance(val, list) else [val]
        except Exception:
            return [raw]
    return []


def format_node_label(node_name: str) -> str:
    mapping = {
        "validator_node": "🛡️ Validator (Self-RAG & Adaptive Routing)",
        "refinement_node": "🔧 Refiner (Query Optimization)",
        "planning_node": "🧭 Planner (Adaptive-RAG & ReAct)",
        "__start__": "👤 User Query",
        "__end__": "🏁 Output Finale",
    }
    return mapping.get(node_name, f"⚙️ {node_name}")


def short_node_badge(node_name: str) -> str:
    mapping = {
        "validator_node": "🛡️ Validator",
        "refinement_node": "🔧 Refiner",
        "planning_node": "🧭 Planner",
    }
    return mapping.get(node_name, node_name)


def format_model_logs_markdown(raw_log: str) -> str:
    """
    Evidenzia in Markdown strutturato i principali segnali emessi dai nodi
    (Validator Reasoning, Self-RAG Critique, Refiner Tool Call, Adaptive-RAG,
    ReAct Thought/Action/Observation, Synthesis Reasoning).
    """
    if not raw_log or not raw_log.strip():
        return "_Nessun log interno emesso in questo passaggio._"

    lines = [ln.rstrip() for ln in raw_log.strip().splitlines() if ln.strip()]
    formatted: List[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("[REASONING]:") or s.startswith("[REFINER REASONING]:") or s.startswith("[Adaptive-RAG Reasoning]:") or s.startswith("[Synthesis Reasoning]:"):
            formatted.append(f"- 💭 **{s.split(':', 1)[0]}:** {s.split(':', 1)[1].strip()}")
        elif s.startswith("[SELF-RAG CRITIQUE]:") or s.startswith("[SELF-RAG"):
            formatted.append(f"- 🔍 **{s}**")
        elif s.startswith("[ACTION LLM]:") or s.startswith("[ADAPTIVE-RAG") or s.startswith("[POST-REFINEMENT"):
            formatted.append(f"- ➡️ **{s}**")
        elif s.startswith("[REFINER TOOL CALL]:") or s.startswith("[REFINER] Modifiche"):
            formatted.append(f"- 🛠️ **{s}**")
        elif s.startswith("[ReAct Thought"):
            formatted.append(f"- 🧠 **{s.split(':', 1)[0]}:** {s.split(':', 1)[1].strip()}")
        elif s.startswith("[ReAct Action"):
            formatted.append(f"- ⚡ **{s}**")
        elif s.startswith("[Observation]:"):
            formatted.append(f"- 📄 **{s[:320]}{'...' if len(s) > 320 else ''}**")
        elif s.startswith("[ReAct Final Answer]:") or s.startswith("[PLANNER] Proposta Final Answer:"):
            formatted.append(f"- ✅ **{s}**")
        else:
            formatted.append(f"  `{s}`")
    return "\n".join(formatted)


def detect_llm_backend_status() -> Dict[str, Any]:
    """Verifica lo stato del backend LLM senza forzare download di pesi GGUF."""
    server_url = os.getenv("LLAMA_SERVER_URL", "").strip()
    if graph._check_server_health(port=8000, timeout=0.6):
        return {
            "ready": True,
            "mode": "llama-server (Continuous Batching)",
            "detail": server_url or "http://127.0.0.1:8000/v1",
        }
    if server_url and "127.0.0.1" not in server_url and "localhost" not in server_url:
        return {
            "ready": True,
            "mode": "llama-server remoto",
            "detail": server_url,
        }

    # Controlla se il GGUF esiste già in locale (senza scaricarlo)
    candidates = [
        graph.LOCAL_PATH,
        os.path.join(REPO_ROOT, "models", graph.DEFAULT_FILENAME),
        os.path.join(os.getcwd(), "models", graph.DEFAULT_FILENAME),
    ]
    for c in candidates:
        if c and os.path.exists(c) and os.path.getsize(c) >= 5 * 1024 * 1024 * 1024:
            return {
                "ready": True,
                "mode": "GGUF locale (ChatLlamaCpp)",
                "detail": os.path.basename(c),
            }

    return {
        "ready": False,
        "mode": "Nessun LLM rilevato",
        "detail": f"Avvia llama-server su porta 8000, inserisci un endpoint remoto o posiziona {graph.DEFAULT_FILENAME} in models/.",
    }


@st.cache_resource(show_spinner=False)
def get_compiled_graph(server_url_key: str, temperature: float):
    """Compila e mantiene in cache il grafo LangGraph per la coppia (endpoint, temperature)."""
    if server_url_key:
        os.environ["LLAMA_SERVER_URL"] = server_url_key
    else:
        os.environ.pop("LLAMA_SERVER_URL", None)

    # Reset singleton solo se cambia configurazione di cache
    graph._cached_llm = None
    llm = graph.get_llama_model(temperature=temperature)
    app = graph.build_graph(llm_instance=llm)
    return app, llm


def build_benchmark_summary_df(db_path: str) -> pd.DataFrame:
    """Costruisce la tabella riepilogativa completa (per Benchmark × Modalità) dal DB selezionato."""
    counts = history_db.get_benchmark_counts(db_path=db_path)
    rows_out = []
    for bench in sorted(counts.keys()):
        for mode in ("full", "baseline"):
            if counts[bench].get(mode, 0) == 0:
                continue
            st_m = history_db.get_history_stats(mode=mode, benchmark=bench, db_path=db_path)
            runs = history_db.get_all_runs(mode=mode, benchmark=bench, db_path=db_path)
            tools_counter: Counter = Counter()
            ref_active = 0
            for r in runs:
                tl = parse_json_list(r.get("refiner_tools"))
                if tl:
                    ref_active += 1
                    tools_counter[tl[0]] += 1
                else:
                    tools_counter["(nessuno)"] += 1
            n = len(runs)
            has_rouge = any(r.get("rouge_l") is not None for r in runs)
            rows_out.append({
                "Benchmark": bench,
                "Modalità": mode.upper(),
                "N": n,
                "Semantic Acc %": round(st_m["mean_accuracy"], 2),
                "Lexical Acc %": round(st_m["mean_lexical_accuracy"], 2),
                "F1 %": round(st_m["mean_f1"], 2),
                "EM %": round(st_m["mean_em"], 2),
                "ROUGE-L %": round(st_m["mean_rouge_l"], 2) if has_rouge else None,
                "Hit %": round(st_m["mean_hit"], 2),
                "Refiner Act. %": round((ref_active / n) * 100, 1) if n else 0.0,
                "Avg Plan": st_m["avg_planning"],
                "Tool Distribution": str(dict(tools_counter)),
            })
    return pd.DataFrame(rows_out)


# =============================================================================
# SIDEBAR: CONFIGURAZIONE, BACKEND LLM & SELEZIONE DB
# =============================================================================
st.title("🧠 Agentic Information Retrieval (IR) System")
st.markdown(
    "*Framework multi-agente ciclico di Information Retrieval basato su **Self-RAG**, **Adaptive-RAG**, **Reflexion**, **Least-to-Most**, **Rewrite-Retrieve-Read**, **Query2doc** e **ReAct**.*"
)

st.sidebar.header("⚙️ Configurazione Sistema")

# Selezione database storico
db_options: Dict[str, str] = {}
if os.path.exists(BENCH_DB_PATH):
    db_options["📦 Benchmark Ufficiali (benchmark_results/agentic_history.db)"] = BENCH_DB_PATH
db_options["🗂️ Database Workspace (agentic_history.db)"] = ROOT_DB_PATH

selected_db_label = st.sidebar.selectbox(
    "Database Storico Attivo",
    options=list(db_options.keys()),
    index=0,
    help="Seleziona quale database SQLite visualizzare nello storico e usare per salvare nuove esecuzioni.",
)
ACTIVE_DB_PATH = db_options[selected_db_label]
history_db.init_history_db(db_path=ACTIVE_DB_PATH)

temperature = st.sidebar.slider(
    "Model Temperature",
    min_value=0.0,
    max_value=1.0,
    value=float(graph.DEFAULT_TEMPERATURE),
    step=0.05,
    help="Impostata di default a 0.1 (stessa configurazione degli esperimenti) per massimizzare coerenza fattuale e stabilità JSON GBNF.",
)

system_choice = st.sidebar.radio(
    "Modalità Sistema IR",
    [
        "🌟 Sistema Integrale — FULL (KB Locale + Web Live)",
        "🏛️ Sistema Baseline — Solo KB Locale",
    ],
    index=0,
    help="FULL consente al Planner Adaptive-RAG di scegliere dinamicamente tra Local KB, Web Live o fusione ibrida (BOTH). BASELINE vincola il retrieval esclusivamente alla KB locale.",
)
is_baseline = "Baseline" in system_choice
active_mode = "baseline" if is_baseline else "full"
Planner.set_retrieval_mode(active_mode)

kb_stats = local_kb.get_stats()
if is_baseline:
    st.sidebar.warning(
        f"⚠️ **Modalità BASELINE Attiva**: il Planner interroga esclusivamente la KB locale ({kb_stats['total_articles']:,} documenti). Accesso Web disabilitato."
    )
else:
    st.sidebar.success(
        f"✅ **Modalità FULL (Ibrida) Attiva**: retrieval adattivo tra KB locale ({kb_stats['total_articles']:,} doc) e Web Search live (Wikipedia + DuckDuckGo)."
    )

st.sidebar.divider()
st.sidebar.subheader("🤖 Backend LLM (Esecuzione Live)")
custom_server_url = st.sidebar.text_input(
    "Endpoint llama-server (opzionale)",
    value=os.getenv("LLAMA_SERVER_URL", ""),
    placeholder="http://127.0.0.1:8000/v1",
    help="Lascia vuoto per rilevare automaticamente llama-server locale su porta 8000 o il file GGUF in models/.",
).strip()
if custom_server_url:
    os.environ["LLAMA_SERVER_URL"] = custom_server_url

llm_status = detect_llm_backend_status()
if llm_status["ready"]:
    st.sidebar.success(f"🟢 **{llm_status['mode']}**\n\n`{llm_status['detail']}`")
else:
    st.sidebar.info(f"🟡 **{llm_status['mode']}**\n\n{llm_status['detail']}")

st.sidebar.divider()
st.sidebar.subheader("📚 Knowledge Base Locale")
st.sidebar.metric("Documenti Indicizzati", f"{kb_stats['total_articles']:,}")
if st.sidebar.button("🔄 Inizializza / Verifica KB Locale"):
    with st.spinner("Verifica database locale SQLite + BM25..."):
        local_kb.init_db(force_reseed=False)
        st.sidebar.success("Database locale pronto!")
        st.rerun()

st.sidebar.divider()
st.sidebar.subheader("📊 Riepilogo Database Attivo")
db_stats = history_db.get_history_stats(db_path=ACTIVE_DB_PATH)
st.sidebar.metric("Esecuzioni Archiviate", db_stats["total_runs"])
st.sidebar.metric("Semantic Accuracy Media", f"{db_stats['mean_accuracy']:.1f}%")
st.sidebar.metric("Macro F1 Media", f"{db_stats['mean_f1']:.1f}%")


# =============================================================================
# TABS PRINCIPALI
# =============================================================================
tab_exec, tab_history, tab_charts, tab_kb, tab_arch, tab_papers = st.tabs([
    "🚀 Esecuzione Agente Live",
    "📊 Storico & Benchmark",
    "📈 Grafici Benchmark",
    "📖 Knowledge Base Locale",
    "🏗️ Architettura & Flusso",
    "📄 Riferimenti Accademici",
])


# =============================================================================
# TAB 1: ESECUZIONE AGENTE REALE CON STREAMING LIVE DEI PASSAGGI E MESSAGGI
# =============================================================================
with tab_exec:
    st.subheader("Interrogazione Live del Grafo Multi-Agente (LangGraph)")
    st.caption(
        "Mostra in tempo reale ogni passaggio tra **Validator**, **Refiner** e **Planner**, "
        "lo stato scambiato tra i nodi (query raffinate, tool scelti, feedback Reflexion, documenti) "
        "e i messaggi/ragionamenti interni emessi dal modello LLM."
    )

    preset_dict = {
        "Personalizzata...": {"query": "", "gold": "", "bench": "INTERACTIVE"},
        "[HotpotQA · Decompose] Were Scott Derrickson and Ed Wood of the same nationality?": {
            "query": "Were Scott Derrickson and Ed Wood of the same nationality?",
            "gold": "yes",
            "bench": "HOTPOTQA",
        },
        "[HotpotQA · Multi-Hop] What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?": {
            "query": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
            "gold": "Chief of Protocol",
            "bench": "HOTPOTQA",
        },
        "[AmbigNQ · Rewrite] Who won the final hoh big brother 20?": {
            "query": "Who won the final hoh big brother 20?",
            "gold": "Kaycee Clark",
            "bench": "AMBIGNQ",
        },
        "[AmbigNQ · Ambiguous] How long do contestants get to answer on jeopardy?": {
            "query": "How long do contestants get to answer on jeopardy?",
            "gold": "5 seconds",
            "bench": "AMBIGNQ",
        },
        "[MS MARCO · Query2doc] caesura literary definition": {
            "query": "caesura literary definition",
            "gold": "A grammatical pause or break in a line of poetry, usually near the middle of the line.",
            "bench": "MS_MARCO",
        },
        "[MS MARCO · Query2doc] cost to frame basement": {
            "query": "cost to frame basement",
            "gold": "$2,000 to $5,000",
            "bench": "MS_MARCO",
        },
    }

    col_input, col_preset = st.columns([3, 2])
    with col_preset:
        selected_preset = st.selectbox("Esempi Multi-Benchmark (3 tool Refiner)", list(preset_dict.keys()))
    preset_info = preset_dict[selected_preset]

    with col_input:
        user_query = st.text_input(
            "Inserisci la query dell'utente:",
            value=preset_info["query"],
            placeholder="Es. Were Scott Derrickson and Ed Wood of the same nationality?",
        )

    with st.expander("⚙️ Opzioni Avanzate, Ground Truth & LLM-as-a-Judge", expanded=False):
        c_opt1, c_opt2, c_opt3 = st.columns([3, 1, 1])
        with c_opt1:
            gold_input = st.text_input(
                "Gold Answer attesa (opzionale, separa alternative con `|` per multi-gold):",
                value=preset_info["gold"],
                placeholder="Es. yes | oppure: Chief of Protocol",
            )
        with c_opt2:
            use_llm_judge = st.checkbox("Usa LLM-as-a-Judge", value=True, help="Valuta l'equivalenza semantica con il modello a temperatura 0.0.")
        with c_opt3:
            save_to_db = st.checkbox("Salva nel DB attivo", value=True)
        show_raw_logs = st.checkbox("Mostra anche console log grezzo per ogni step", value=False)

    run_btn = st.button("🚀 Avvia Orchestrazione Reale degli Agenti", type="primary", width="stretch")

    if run_btn and user_query.strip():
        query_clean = user_query.strip()
        if not llm_status["ready"] and not custom_server_url:
            st.error(
                "❌ **Nessun backend LLM attivo rilevato.**\n\n"
                "Per eseguire il grafo reale in locale hai 3 opzioni:\n"
                "1. Avvia `llama-server` (con Continuous Batching) su `http://127.0.0.1:8000/v1`.\n"
                "2. Inserisci nella sidebar l'URL di un endpoint `llama-server` remoto (es. da Colab/tunnel).\n"
                f"3. Posiziona il file `{graph.DEFAULT_FILENAME}` nella cartella `models/` (con `llama-cpp-python` installato)."
            )
        else:
            start_time = time.time()
            st.info(
                f"**Query ricevuta:** `{query_clean}`  |  **Modalità:** `{active_mode.upper()}`  |  **Temperatura:** `{temperature}`"
            )

            flow_banner = st.empty()
            live_console_box = st.empty()
            steps_area = st.container()

            try:
                with st.spinner("Connessione al modello LLM e compilazione del grafo LangGraph..."):
                    app, shared_llm = get_compiled_graph(custom_server_url, temperature)

                initial_state: Dict[str, Any] = {
                    "original_query": query_clean,
                    "current_query": query_clean,
                    "retrieved_context": "",
                    "num_refinement": 0,
                    "num_planning": 0,
                    "next_node": "",
                    "feedback_history": [],
                    "final_answer": "",
                    "retrieval_mode": active_mode,
                    "refiner_tools": [],
                }

                running_state: Dict[str, Any] = dict(initial_state)
                flow_nodes: List[str] = ["👤 User"]
                structured_steps: List[Dict[str, Any]] = []
                full_reasoning_blocks: List[str] = []
                prev_node = "__start__"

                flow_banner.markdown(f"**Flusso in corso:** `{' ➔ '.join(flow_nodes)} ➔ ...`")

                def _on_live_stdout(chunk_text: str):
                    tail = "\n".join(chunk_text.splitlines()[-16:])
                    live_console_box.code(tail, language="text")

                orig_stdout = sys.stdout
                tee = LiveStdoutTee(orig_stdout, on_update=_on_live_stdout)
                sys.stdout = tee
                try:
                    step_idx = 0
                    for event in app.stream(initial_state, config={"recursion_limit": 25}):
                        node_log = tee.reset_buffer()
                        for node_name, state_update in event.items():
                            step_idx += 1
                            prev_query = running_state.get("current_query", "")
                            prev_ctx_len = len(running_state.get("retrieved_context", "") or "")
                            prev_fb_len = len(running_state.get("feedback_history", []) or [])

                            if isinstance(state_update, dict):
                                running_state.update(state_update)

                            # Determina messaggio / handoff prodotto da questo nodo
                            next_node = running_state.get("next_node", "")
                            new_query = running_state.get("current_query", "")
                            new_fb = (running_state.get("feedback_history") or [])[prev_fb_len:]
                            new_ctx = (running_state.get("retrieved_context") or "")[prev_ctx_len:].strip()
                            ref_tools = running_state.get("refiner_tools") or []
                            proposed_ans = running_state.get("final_answer") or ""

                            # Aggiorna banner percorso grafo
                            badge = short_node_badge(node_name)
                            if node_name == "refinement_node" and ref_tools:
                                badge = f"{badge} ({ref_tools[-1]})"
                            flow_nodes.append(badge)
                            flow_banner.markdown(f"**Percorso nel Grafo:** `{' ➔ '.join(flow_nodes)}`")

                            # Descrizione transizione
                            if node_name == "validator_node":
                                target_str = {
                                    "route_to_refinement": "🔧 Refiner",
                                    "route_to_planning": "🧭 Planner",
                                    "finish": "🏁 Output Finale",
                                }.get(next_node, next_node or "—")
                                handoff_title = f"{short_node_badge(prev_node)} ➔ 🛡️ Validator ➔ {target_str}"
                            elif node_name == "refinement_node":
                                handoff_title = f"🛡️ Validator ➔ 🔧 Refiner ({ref_tools[-1] if ref_tools else 'noop'}) ➔ 🛡️ Validator"
                            elif node_name == "planning_node":
                                handoff_title = f"🛡️ Validator ➔ 🧭 Planner (Ciclo {running_state.get('num_planning', 0)}) ➔ 🛡️ Validator"
                            else:
                                handoff_title = f"{prev_node} ➔ {node_name}"

                            step_record: Dict[str, Any] = {
                                "step": step_idx,
                                "node": node_name,
                                "transition": handoff_title,
                                "next_node": next_node,
                                "num_refinement": running_state.get("num_refinement", 0),
                                "num_planning": running_state.get("num_planning", 0),
                                "refiner_tools": list(ref_tools),
                                "current_query": new_query,
                                "new_feedback": list(new_fb),
                                "proposed_final_answer": proposed_ans,
                                "new_context_chars": len(new_ctx),
                                "model_log": node_log.strip(),
                            }
                            structured_steps.append(step_record)
                            full_reasoning_blocks.append(
                                f"=== STEP {step_idx}: {handoff_title} ===\n{node_log.strip()}"
                            )

                            # Render immediato della card dello step
                            with steps_area:
                                with st.expander(f"Step {step_idx} · {handoff_title}", expanded=True):
                                    m1, m2, m3, m4 = st.columns(4)
                                    m1.metric("Nodo", short_node_badge(node_name))
                                    m2.metric("Routing / Stato", (next_node or "RETURN").upper())
                                    m3.metric("Cicli Ref / Plan", f"{running_state.get('num_refinement', 0)} / {running_state.get('num_planning', 0)}")
                                    m4.metric("Tool Refiner", ", ".join(ref_tools) if ref_tools else "nessuno")

                                    # Messaggio esplicito scambiato tra entità
                                    if node_name == "refinement_node" and new_query != prev_query:
                                        st.markdown("**📨 Messaggio inviato dal Refiner al Validator (Query Raffinata/Decomposta/Espansa):**")
                                        st.code(new_query, language="text")

                                    if new_fb:
                                        st.markdown("**💬 Feedback / Riflessione passata nello stato condiviso (`feedback_history`):**")
                                        for fb_item in new_fb:
                                            st.info(fb_item)

                                    if node_name == "planning_node":
                                        if new_ctx:
                                            with st.expander(f"📄 Nuovi Documenti Recuperati dal Planner (+{len(new_ctx)} char)", expanded=False):
                                                st.text(new_ctx[:6000] + ("\n...[troncato]..." if len(new_ctx) > 6000 else ""))
                                        if proposed_ans:
                                            st.markdown("**📨 Proposta di Risposta inviata dal Planner al Validator:**")
                                            st.success(proposed_ans)

                                    st.markdown("**🧠 Ragionamento & Messaggi Interni del Modello:**")
                                    st.markdown(format_model_logs_markdown(node_log))

                                    if show_raw_logs and node_log.strip():
                                        st.code(node_log.strip(), language="text")

                            prev_node = node_name
                finally:
                    sys.stdout = orig_stdout
                    live_console_box.empty()

                flow_nodes.append("🏁 FINISH")
                flow_banner.markdown(f"**Percorso Completo nel Grafo:** `{' ➔ '.join(flow_nodes)}`")

                exec_time = round(time.time() - start_time, 2)
                final_ans = (running_state.get("final_answer") or "").strip() or "Nessuna risposta generata."
                final_ctx = running_state.get("retrieved_context") or ""
                final_tools = running_state.get("refiner_tools") or []
                final_fb = running_state.get("feedback_history") or []

                st.divider()
                st.success("### 🏁 Risposta Finale Verificata (Self-RAG Grounded)")
                st.markdown(f"> **{final_ans}**")
                st.caption(
                    f"⏱️ Durata: **{exec_time:.1f}s** | Cicli Refinement: **{running_state.get('num_refinement', 0)}** | "
                    f"Cicli Planning: **{running_state.get('num_planning', 0)}** | "
                    f"Tool Refiner: `{final_tools if final_tools else 'nessuno'}`"
                )

                # Valutazione opzionale contro Gold Answer
                eval_res: Optional[Dict[str, Any]] = None
                golds_list = [g.strip() for g in gold_input.split("|") if g.strip()] if gold_input else []
                if golds_list:
                    with st.spinner("Valutazione metriche QA (EM, F1, ROUGE-L, Hit + LLM Judge)..."):
                        eval_res = history_db.evaluate_qa_multi(
                            question=query_clean,
                            prediction=final_ans,
                            gold_answers=golds_list,
                            context=final_ctx,
                            llm_judge=shared_llm if use_llm_judge else None,
                        )
                    st.markdown("#### 📈 Valutazione rispetto alla Gold Answer")
                    ec1, ec2, ec3, ec4, ec5, ec6 = st.columns(6)
                    ec1.metric("Esito (Judge)", "✅ OK" if eval_res["is_correct"] else "❌ Mismatch")
                    ec2.metric("Lexical Acc", f"{eval_res['lexical_accuracy'] * 100:.0f}%")
                    ec3.metric("F1", f"{eval_res['f1'] * 100:.1f}%")
                    ec4.metric("EM", f"{eval_res['em'] * 100:.0f}%")
                    ec5.metric("ROUGE-L", f"{eval_res['rouge_l'] * 100:.1f}%")
                    ec6.metric("Hit", f"{eval_res['hit'] * 100:.0f}%")
                    if eval_res.get("judge_reasoning"):
                        st.info(f"**LLM Judge Reasoning:** {eval_res['judge_reasoning']}")

                # Salvataggio opzionale nel DB attivo
                if save_to_db:
                    new_run_id = history_db.log_query_run(
                        query=query_clean,
                        final_answer=final_ans,
                        gold_answer=" | ".join(golds_list),
                        is_correct=eval_res["is_correct"] if eval_res else None,
                        f1=eval_res["f1"] if eval_res else None,
                        precision=eval_res["precision"] if eval_res else None,
                        recall=eval_res["recall"] if eval_res else None,
                        em=eval_res["em"] if eval_res else None,
                        accuracy=eval_res["accuracy"] if eval_res else None,
                        rouge_l=eval_res["rouge_l"] if eval_res else None,
                        hit=eval_res["hit"] if eval_res else None,
                        lexical_accuracy=eval_res["lexical_accuracy"] if eval_res else None,
                        judge_reasoning=eval_res["judge_reasoning"] if eval_res else "",
                        num_refinement=running_state.get("num_refinement", 0),
                        num_planning=running_state.get("num_planning", 0),
                        refiner_tools=final_tools,
                        steps_trace=structured_steps,
                        reasoning="\n\n".join(full_reasoning_blocks),
                        retrieved_context=final_ctx,
                        feedback_history=final_fb,
                        execution_time_sec=exec_time,
                        system_mode=active_mode,
                        benchmark_name=preset_info["bench"] if user_query.strip() == preset_info["query"] else "INTERACTIVE",
                        db_path=ACTIVE_DB_PATH,
                    )
                    st.toast(f"✅ Esecuzione #{new_run_id} salvata in {os.path.basename(ACTIVE_DB_PATH)}!", icon="💾")
            except Exception as exc:
                st.error(f"❌ Errore durante l'esecuzione del grafo multi-agente: `{exc}`")


# =============================================================================
# TAB 2: STORICO ESECUZIONI & BENCHMARK (MULTI-BENCHMARK + TRACE INSPECTOR)
# =============================================================================
with tab_history:
    st.subheader("📊 Storico Esecuzioni, Benchmark & Trace Inspector")
    st.caption(f"Database attivo: `{ACTIVE_DB_PATH}`")

    bench_counts = history_db.get_benchmark_counts(db_path=ACTIVE_DB_PATH)
    available_benchmarks = sorted(bench_counts.keys())

    # Tabella riepilogativa globale multi-benchmark
    if available_benchmarks:
        with st.expander("🏆 Riepilogo Comparativo Multi-Benchmark (FULL vs BASELINE)", expanded=True):
            df_summary = build_benchmark_summary_df(ACTIVE_DB_PATH)
            st.dataframe(df_summary, width="stretch", hide_index=True)

    # Filtri Benchmark + Modalità
    f_col1, f_col2 = st.columns([2, 3])
    with f_col1:
        bench_choices = ["🌐 Tutti i Benchmark"] + available_benchmarks
        selected_bench = st.selectbox("Filtra per Benchmark:", bench_choices, index=0)
        bench_arg = None if selected_bench.startswith("🌐") else selected_bench

    mode_counts = history_db.get_mode_counts(benchmark=bench_arg, db_path=ACTIVE_DB_PATH)
    with f_col2:
        selected_mode_filter = st.radio(
            "Filtra per Modalità:",
            [
                f"🌐 Tutte ({mode_counts['total']})",
                f"🌟 FULL ({mode_counts['full']})",
                f"🏛️ BASELINE ({mode_counts['baseline']})",
            ],
            horizontal=True,
        )

    mode_arg = None
    if "FULL" in selected_mode_filter:
        mode_arg = "full"
    elif "BASELINE" in selected_mode_filter:
        mode_arg = "baseline"

    # Delta FULL vs BASELINE sul benchmark selezionato
    if mode_counts["full"] > 0 and mode_counts["baseline"] > 0:
        f_st = history_db.get_history_stats(mode="full", benchmark=bench_arg, db_path=ACTIVE_DB_PATH)
        b_st = history_db.get_history_stats(mode="baseline", benchmark=bench_arg, db_path=ACTIVE_DB_PATH)
        scope_lbl = bench_arg or "Tutti i Benchmark"
        with st.expander(f"⚖️ Confronto Diretto FULL vs BASELINE ({scope_lbl})", expanded=True):
            dc1, dc2, dc3, dc4, dc5 = st.columns(5)
            dc1.metric("Semantic Acc (FULL)", f"{f_st['mean_accuracy']:.1f}%", delta=f"{f_st['mean_accuracy'] - b_st['mean_accuracy']:+.1f}%")
            dc2.metric("Lexical Acc (FULL)", f"{f_st['mean_lexical_accuracy']:.1f}%", delta=f"{f_st['mean_lexical_accuracy'] - b_st['mean_lexical_accuracy']:+.1f}%")
            dc3.metric("Macro F1 (FULL)", f"{f_st['mean_f1']:.1f}%", delta=f"{f_st['mean_f1'] - b_st['mean_f1']:+.1f}%")
            dc4.metric("Exact Match (FULL)", f"{f_st['mean_em']:.1f}%", delta=f"{f_st['mean_em'] - b_st['mean_em']:+.1f}%")
            dc5.metric("Retrieval Hit (FULL)", f"{f_st['mean_hit']:.1f}%", delta=f"{f_st['mean_hit'] - b_st['mean_hit']:+.1f}%")

    # KPI aggregati sul filtro corrente
    stats = history_db.get_history_stats(mode=mode_arg, benchmark=bench_arg, db_path=ACTIVE_DB_PATH)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("🎯 Semantic Acc", f"{stats['mean_accuracy']:.1f}%")
    k2.metric("🔤 Lexical Acc", f"{stats['mean_lexical_accuracy']:.1f}%")
    k3.metric("📐 Macro F1", f"{stats['mean_f1']:.1f}%")
    k4.metric("✅ Exact Match", f"{stats['mean_em']:.1f}%")
    k5.metric("📄 Retrieval Hit", f"{stats['mean_hit']:.1f}%")
    k6.metric("🔢 Esecuzioni", f"{stats['total_runs']}")

    st.divider()

    all_runs = history_db.get_all_runs(mode=mode_arg, benchmark=bench_arg, db_path=ACTIVE_DB_PATH)
    if not all_runs:
        st.warning("Nessuna esecuzione registrata per i filtri selezionati.")
    else:
        table_data = []
        for r in all_runs:
            tools_l = parse_json_list(r.get("refiner_tools"))
            table_data.append({
                "ID": r["id"],
                "Benchmark": r.get("benchmark_name", "HOTPOTQA"),
                "Modalità": "🌟 FULL" if r.get("system_mode") == "full" else "🏛️ BASE",
                "Domanda": r["query"][:65] + ("..." if len(r["query"]) > 65 else ""),
                "Gold": (r["gold_answer"] or "-")[:40],
                "Risposta Agente": (r["final_answer"] or "")[:55] + ("..." if len(r["final_answer"] or "") > 55 else ""),
                "Esito": "✅" if r["is_correct"] == 1 else ("❌" if r["is_correct"] == 0 else "ℹ️"),
                "F1": f"{r['f1_score'] * 100:.0f}%" if r["f1_score"] is not None else "-",
                "EM": f"{r['exact_match'] * 100:.0f}%" if r["exact_match"] is not None else "-",
                "ROUGE-L": f"{r['rouge_l'] * 100:.0f}%" if r.get("rouge_l") is not None else "-",
                "Hit": "✓" if r.get("hit") else ("✗" if r.get("hit") is not None else "-"),
                "Refiner Tool": ", ".join(tools_l) if tools_l else "(nessuno)",
                "Ref/Plan": f"{r['num_refinement']}/{r['num_planning']}",
                "Durata": f"{r['execution_time_sec']:.1f}s",
            })

        st.subheader("📋 Registro Esecuzioni")
        st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)

        csv_data = pd.DataFrame(all_runs).to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Esporta Selezione Corrente (CSV)",
            data=csv_data,
            file_name=f"agentic_ir_{(bench_arg or 'all').lower()}_{(mode_arg or 'all').lower()}.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("🔍 Trace & Message Inspector (Singola Esecuzione)")

        run_options = {
            r["id"]: (
                f"#{r['id']} [{r.get('benchmark_name', 'HOTPOTQA')} · "
                f"{'FULL' if r.get('system_mode') == 'full' else 'BASE'}] "
                f"{'✅' if r['is_correct'] == 1 else '❌' if r['is_correct'] == 0 else 'ℹ️'} | "
                f"{r['query'][:65]}"
            )
            for r in all_runs
        }
        selected_run_id = st.selectbox(
            "Seleziona un'esecuzione da ispezionare:",
            options=list(run_options.keys()),
            format_func=lambda x: run_options[x],
        )

        if selected_run_id:
            details = history_db.get_run_details(selected_run_id, db_path=ACTIVE_DB_PATH)
            if details:
                col_l, col_r = st.columns([3, 2])
                with col_l:
                    st.markdown("#### ❓ Domanda Utente")
                    st.info(f"**{details['query']}**")
                    tools_det = parse_json_list(details.get("refiner_tools"))
                    st.caption(
                        f"Benchmark: **{details.get('benchmark_name', 'HOTPOTQA')}** | "
                        f"Modalità: **{(details.get('system_mode') or 'full').upper()}** | "
                        f"Tool Refiner: `{tools_det if tools_det else 'nessuno (diretto al Planner)'}` | "
                        f"Timestamp: `{details.get('timestamp', '-')}`"
                    )
                    c_g, c_p = st.columns(2)
                    with c_g:
                        st.markdown("**Gold Answer:**")
                        st.code(details["gold_answer"] or "Non specificata", language="text")
                    with c_p:
                        st.markdown("**Predicted Answer:**")
                        st.code(details["final_answer"] or "", language="text")
                    if details.get("judge_reasoning"):
                        st.markdown("**⚖️ Valutazione LLM-as-a-Judge:**")
                        st.caption(details["judge_reasoning"])

                with col_r:
                    st.markdown("#### 📈 Metriche Esecuzione")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Semantic Acc", "✅ 100%" if details["is_correct"] == 1 else ("❌ 0%" if details["is_correct"] == 0 else "N/A"))
                    m2.metric("Macro F1", f"{details['f1_score'] * 100:.1f}%" if details["f1_score"] is not None else "N/A")
                    m3.metric("Exact Match", f"{details['exact_match'] * 100:.0f}%" if details["exact_match"] is not None else "N/A")

                    m4, m5, m6 = st.columns(3)
                    m4.metric("ROUGE-L", f"{details['rouge_l'] * 100:.1f}%" if details.get("rouge_l") is not None else "—")
                    m5.metric("Retrieval Hit", "✓ Sì" if details.get("hit") else ("✗ No" if details.get("hit") is not None else "N/A"))
                    m6.metric("Durata / Cicli", f"{details['execution_time_sec']:.1f}s ({details['num_refinement']}R/{details['num_planning']}P)")

                # Flusso dei passaggi
                parsed_steps = parse_json_list(details.get("steps_trace"))
                if parsed_steps:
                    node_chain = []
                    for s_item in parsed_steps:
                        if isinstance(s_item, dict):
                            node_chain.append(short_node_badge(s_item.get("node", "?")))
                        else:
                            node_chain.append(short_node_badge(str(s_item)))
                    st.markdown(f"**🔀 Flusso Nodi Attraversati:** `👤 User ➔ {' ➔ '.join(node_chain)} ➔ 🏁 END`")

                with st.expander("📍 Passaggi Dettagliati tra Agenti (`steps_trace`)", expanded=True):
                    if parsed_steps:
                        for idx, step_item in enumerate(parsed_steps, 1):
                            if isinstance(step_item, dict):
                                title_s = step_item.get("transition") or f"Step {idx}: {format_node_label(step_item.get('node', ''))}"
                                st.markdown(f"**{idx}. {title_s}**")
                                if step_item.get("model_log"):
                                    st.markdown(format_model_logs_markdown(step_item["model_log"]))
                                else:
                                    st.json(step_item)
                            else:
                                st.markdown(f"**Step {idx}:** {format_node_label(str(step_item))}")
                    else:
                        st.caption("Nessuna traccia registrata.")

                with st.expander("🧠 Ragionamento e Messaggi Registrati (`reasoning`)", expanded=True):
                    if details.get("reasoning"):
                        st.code(details["reasoning"], language="text")
                    else:
                        st.caption("Nessun log di ragionamento registrato.")

                with st.expander("💬 Feedback Self-RAG / Reflexion (`feedback_history`)", expanded=True):
                    fb_list = parse_json_list(details.get("feedback_history"))
                    if fb_list:
                        for idx, fb in enumerate(fb_list, 1):
                            st.info(f"**Messaggio #{idx}:** {fb}")
                    else:
                        st.caption("Nessun ciclo di feedback/autocorrezione (risolta al primo passaggio).")

                with st.expander("📄 Contesto Documentale Recuperato (`retrieved_context`)", expanded=False):
                    if details.get("retrieved_context"):
                        st.text(details["retrieved_context"])
                    else:
                        st.caption("Nessun contesto registrato.")


# =============================================================================
# TAB 3: GRAFICI BENCHMARK (300 DPI)
# =============================================================================
with tab_charts:
    st.subheader("📈 Grafici Comparativi dei Benchmark (300 DPI)")
    chart_specs = [
        (
            "01_semantic_accuracy_full_vs_baseline.png",
            "1. Semantic Accuracy: FULL (Ibrido) vs BASELINE (Locale)",
            "Confronto diretto su HotpotQA, AmbigNQ, MS MARCO e media globale (+13.3% medio per FULL).",
        ),
        (
            "02_multi_metric_comparison.png",
            "2. Profilo Multi-Metrica per Benchmark",
            "Semantic Acc, Lexical Acc, F1, Exact Match, ROUGE-L e Retrieval Hit affiancati.",
        ),
        (
            "03_refiner_tool_specialization.png",
            "3. Specializzazione Agentica del Query Refiner",
            "Selezione autonoma dei 3 tool (Least-to-Most, Rewrite-Retrieve-Read, Query2doc) e attivazione del loop Self-RAG → Refiner.",
        ),
        (
            "04_hybrid_retrieval_sources_full.png",
            "4. Composizione Dinamica delle Fonti in Modalità FULL",
            "Ripartizione tra Solo Local KB, Fusione Ibrida (Local + Web) e Solo Web Live decisa da Adaptive-RAG.",
        ),
        (
            "05_planning_cycles_and_latency.png",
            "5. Convergenza (Cicli di Planning) e Latenza per Query",
            "Quota di query risolte al 1° ciclo vs retry Self-RAG vs limite massimo (4 cicli), con latenza media e mediana.",
        ),
        (
            "06_hit_vs_accuracy_error_analysis.png",
            "6. Error Analysis: Semantic Accuracy condizionata al Retrieval Hit",
            "Confronto tra accuratezza quando la gold compare letteralmente nel contesto (Hit=1) vs assenza letterale (Hit=0).",
        ),
    ]

    found_any = False
    for fname, title, caption in chart_specs:
        fpath = os.path.join(CHARTS_DIR, fname)
        if os.path.exists(fpath):
            found_any = True
            st.markdown(f"#### {title}")
            st.image(fpath, width="stretch")
            st.caption(caption)
            st.divider()

    if not found_any:
        st.info(
            f"Nessun grafico trovato in `{CHARTS_DIR}`. Esegui `python benchmark_results/generate_charts.py` per generarli."
        )


# =============================================================================
# TAB 4: KNOWLEDGE BASE LOCALE
# =============================================================================
with tab_kb:
    st.subheader("📚 Esplorazione della Knowledge Base Locale")
    st.markdown(
        f"Database SQLite con indice **Full-Text Search (FTS5)** e ranking **BM25Okapi** ({kb_stats['total_articles']:,} documenti indicizzati)."
    )

    search_col1, search_col2 = st.columns([3, 1])
    with search_col1:
        kb_query = st.text_input(
            "Cerca direttamente nella Knowledge Base locale:",
            placeholder="Es. Scott Derrickson, caesura literary definition, Jeopardy...",
        )
    with search_col2:
        top_k_slider = st.slider("Numero di risultati (top-k):", 1, 5, 3)

    if kb_query:
        kb_results = local_kb.search_index(kb_query, top_k=top_k_slider)
        st.markdown("#### Risultati della Ricerca:")
        st.text(kb_results)

    st.divider()
    st.subheader("📑 Anteprima Documenti nel Database (primi 200)")
    conn = sqlite3.connect(local_kb.DB_PATH)
    df_articles = pd.read_sql_query(
        "SELECT id, title, category, length(text) as char_count FROM articles ORDER BY id DESC LIMIT 200",
        conn,
    )
    conn.close()
    st.dataframe(df_articles, width="stretch", hide_index=True)

    st.divider()
    st.subheader("➕ Aggiungi Nuovo Documento alla Knowledge Base")
    with st.form("add_article_form"):
        new_title = st.text_input("Titolo del documento:")
        new_category = st.text_input("Categoria:", value="General")
        new_text = st.text_area("Contenuto testuale:")
        submit_btn = st.form_submit_button("Aggiungi Documento")
        if submit_btn and new_title and new_text:
            if local_kb.add_article(new_title, new_text, new_category):
                st.success(f"Documento '{new_title}' aggiunto con successo alla KB locale!")
                st.rerun()
            else:
                st.error("Errore durante l'inserimento del documento.")


# =============================================================================
# TAB 5: ARCHITETTURA & FLUSSO
# =============================================================================
with tab_arch:
    st.subheader("🏗️ Architettura Multi-Agente Ciclica")
    st.markdown(
        """
        A differenza del RAG lineare tradizionale, questo sistema implementa un grafo ciclico **100% agentico**:
        1. **Validator**: Agisce da *Conductor* (classificazione semantica Turno 0) e *Self-RAG Judge* (`IsRel`, `IsSup`), includendo il **feedback loop Self-RAG → Refiner** quando il primo retrieval è off-topic.
        2. **Refiner**: Seleziona autonomamente tra **Least-to-Most** (`decompose_query`), **Rewrite-Retrieve-Read** (`rewrite_query`) e **Query2doc** (`expand_query`) senza effettuare retrieval.
        3. **Planner**: Implementa **Adaptive-RAG** (scelta dinamica tra `SINGLE_RETRIEVAL` e `MULTI_STEP` ReAct, e tra `LOCAL_KB`, `WEB` e fusione ibrida `BOTH`) e sintesi grounded.
        """
    )

    st.code(
        """
         +-----------------------+
         |      User Query       |
         +-----------------------+
                     |
                     v
         +-----------------------+ <--------------------+
         |    Validator Node     |                      |
         | (Adaptive + Self-RAG) |                      |
         +-----------------------+                      |
           /         |         \\                        |
    (Refine)      (Plan)     (Finish)                   |
          /          |           \\                      |
         v           v            v                     |
    +---------+  +---------+   [ END ]                  |
    | Refiner |  | Planner |                            |
    +---------+  +---------+                            |
         \\           /                                  |
          +---------+-----------------------------------+
        """,
        language="text",
    )


# =============================================================================
# TAB 6: RIFERIMENTI ACCADEMICI
# =============================================================================
with tab_papers:
    st.subheader("📄 Fondamenti Accademici e Paper di Riferimento")
    papers_data = [
        {"Paper": "Self-RAG (Asai et al., ICLR 2024)", "Ruolo": "Critique tokens (is_context_relevant, is_query_answered) per verificare pertinenza e grounding contro allucinazioni."},
        {"Paper": "Reflexion (Shinn et al., NeurIPS 2023)", "Ruolo": "Buffer di memoria verbale (feedback_history) per autocorrezione tra cicli Validator ↔ Refiner/Planner."},
        {"Paper": "Adaptive-RAG (Jeong et al., NAACL 2024)", "Ruolo": "Routing della complessità e selezione dinamica di strategia (Single vs Multi-Step) e fonte (Local KB, Web, Both)."},
        {"Paper": "Least-to-Most Prompting (Zhou et al., ICLR 2023)", "Ruolo": "Scomposizione di query comparative/complesse in sotto-domande atomiche (decompose_query)."},
        {"Paper": "Rewrite-Retrieve-Read (Ma et al., EMNLP 2023)", "Ruolo": "Disambiguazione, espansione acronimi e rimozione rumore conversazionale (rewrite_query)."},
        {"Paper": "Query2doc (Wang et al., EMNLP 2023)", "Ruolo": "Generazione di pseudo-documenti fattuali dichiarativi per espandere query telegrafiche (expand_query)."},
        {"Paper": "ReAct (Yao et al., ICLR 2023)", "Ruolo": "Ciclo iterativo Thought-Action-Observation nel Planner per retrieval multi-hop."},
        {"Paper": "IRCoT (Trivedi et al., ACL 2023)", "Ruolo": "Interleaving tra Chain-of-Thought e retrieval incrementale con preservazione del contesto."},
        {"Paper": "Self-Ask (Press et al., EMNLP 2023)", "Ruolo": "Domande intermedie per colmare il compositionality gap su query multi-hop."},
        {"Paper": "Agentic IR (Zhang et al., CIKM 2024 / Wu et al., 2025)", "Ruolo": "Paradigma agentico con pianificazione, riflessione e uso autonomo di tool."},
    ]
    st.table(pd.DataFrame(papers_data))
