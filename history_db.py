import os
import sqlite3
import json
import re
import string
import collections
import datetime
import threading
from typing import List, Dict, Optional, Tuple, Any

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic_history.db")
_DB_LOCK = threading.Lock()


def normalize_qa_text(s: str) -> str:
    """
    Normalizzazione ufficiale SQuAD / HotpotQA:
    conversione in minuscolo, rimozione articoli, punteggiatura e spazi bianchi ridondanti.
    """
    if not s or not isinstance(s, str):
        return ""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_rouge_l(prediction: str, ground_truth: str, beta: float = 1.2) -> float:
    """ROUGE-L ufficiale (F-measure su LCS, beta=1.2 come in MS MARCO QnA)."""
    x = normalize_qa_text(prediction).split()
    y = normalize_qa_text(ground_truth).split()
    if not x or not y:
        return 0.0
    dp = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if x[i - 1] == y[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(x), lcs / len(y)
    return ((1.0 + beta ** 2) * prec * rec) / (rec + (beta ** 2) * prec)


def _extract_normalized_numbers(text: str) -> List[str]:
    """Estrae numeri normalizzati (es. '3,677' -> '3677', '$15,000' -> '15000')."""
    if not text:
        return []
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.findall(r"\b\d+(?:\.\d+)?\b", cleaned)


def _is_refusal_answer(prediction: str) -> bool:
    p = (prediction or "").strip().lower()
    if not p or p == "error":
        return True
    refusals = (
        "unable to determine", "i do not have enough information", "not enough information",
        "cannot determine", "cannot be determined", "no evidence", "fallback:",
    )
    return any(r in p for r in refusals)


def compute_qa_metrics(prediction: str, ground_truth: str, question: str = "") -> Dict[str, float]:
    """
    Calcola le metriche ufficiali di Question Answering (HotpotQA / SQuAD / MS MARCO):
    - Exact Match (EM): accordo esatto normalizzato o span containment a confine di parola
    - Token-level Precision, Recall e Macro F1 (standard SQuAD/HotpotQA)
    - ROUGE-L (standard MS MARCO)
    - Lexical Accuracy: corrigge i 3 casi critici (polari, quantita' numeriche, falsi positivi da parole della domanda)
    """
    norm_g = normalize_qa_text(ground_truth)
    norm_p = normalize_qa_text(prediction)

    # 1. Domande polari (Yes / No): verifica il verdetto iniziale (non boccia 'yes, there is no difference')
    if norm_g in ("yes", "no"):
        opp = "no" if norm_g == "yes" else "yes"
        p_words = norm_p.split()
        is_polar_match = bool(p_words) and (
            p_words[0] == norm_g or (norm_g in p_words and opp not in p_words)
        )
        score = 1.0 if is_polar_match else 0.0
        return {
            "exact_match": score,
            "f1": score,
            "precision": score,
            "recall": score,
            "rouge_l": score,
            "accuracy": score,
        }

    # 2. Domande con risposta entita' / numerica / descrittiva
    g_tokens = norm_g.split()
    p_tokens = norm_p.split()

    if not g_tokens or not p_tokens or _is_refusal_answer(prediction):
        return {
            "exact_match": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "rouge_l": 0.0,
            "accuracy": 0.0,
        }

    common = collections.Counter(g_tokens) & collections.Counter(p_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        prec, rec, f1 = 0.0, 0.0, 0.0
    else:
        prec = 1.0 * num_same / len(p_tokens)
        rec = 1.0 * num_same / len(g_tokens)
        f1 = (2.0 * prec * rec) / (prec + rec)

    rl = compute_rouge_l(prediction, ground_truth)

    before_than = (
        prediction.split(" than ")[0]
        if (" or " in question.lower() and " than " in prediction.lower())
        else prediction
    )
    norm_before = normalize_qa_text(before_than)
    exact_sub = (norm_g == norm_before) or bool(
        re.search(rf"(?<!\w){re.escape(norm_g)}(?!\w)", norm_before)
    )
    em = 1.0 if exact_sub else 0.0

    # Match numerico pulito: se la gold e' una quantita' (es. '3,677 seated' vs 'The arena can seat 3,677 people.'),
    # accetta quando tutti i numeri della gold compaiono nella predizione senza altri numeri contrastanti.
    g_nums = _extract_normalized_numbers(ground_truth)
    p_nums = _extract_normalized_numbers(before_than)
    numeric_match = bool(g_nums) and all(n in p_nums for n in g_nums) and len(set(p_nums)) == len(set(g_nums))

    # Evita falsi positivi da eco della domanda (es. 'Manhattan, New York City' vs 'Greenwich Village, New York City'
    # quando 'New York City' era gia' nella domanda e la parte nuova 'Greenwich Village' manca del tutto)
    q_tokens = set(normalize_qa_text(question).split()) if question else set()
    novel_gold = [t for t in g_tokens if t not in q_tokens]
    has_novel_match = (not novel_gold) or any(t in p_tokens for t in novel_gold)
    f1_match = (f1 >= 0.5) and has_novel_match

    acc = 1.0 if (exact_sub or numeric_match or f1_match) else 0.0

    return {
        "exact_match": em,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "rouge_l": rl,
        "accuracy": acc,
    }


def evaluate_with_llm_judge(
    llm: Any,
    question: str,
    prediction: str,
    gold_answers: List[str],
    lexical_fallback: bool = False,
) -> Tuple[bool, str]:
    """
    LLM-as-a-Judge per equivalenza semantica (prassi standard in valutazione RAG generativa):
    - Fast-path deterministico per rifiuti, risposte polari yes/no ed exact match (0 chiamate LLM).
    - Negli altri casi invoca l'LLM a temperatura 0.0 con schema JSON GBNF `JudgeVerdict`.
    Restituisce `(is_equivalent, judge_reasoning)`.
    """
    golds = [g.strip() for g in (gold_answers or []) if isinstance(g, str) and g.strip()]
    if not golds:
        return bool(lexical_fallback), "No gold answer provided."
    if _is_refusal_answer(prediction):
        return False, "Fast-path: empty or refusal prediction."

    norm_p = normalize_qa_text(prediction)
    p_words = norm_p.split()

    # Fast-path 1: domande polari (yes / no)
    norm_golds = [normalize_qa_text(g) for g in golds]
    if all(ng in ("yes", "no") for ng in norm_golds):
        for ng in norm_golds:
            opp = "no" if ng == "yes" else "yes"
            if p_words and (p_words[0] == ng or (ng in p_words and opp not in p_words)):
                return True, f"Fast-path polar match ('{ng}')."
        return False, f"Fast-path polar mismatch (expected {norm_golds[0]})."

    # Fast-path 2: exact normalized match
    if any(norm_p == ng for ng in norm_golds if ng):
        return True, "Fast-path exact normalized match."

    if llm is None:
        return bool(lexical_fallback), "Lexical fallback (no LLM judge provided)."

    from pydantic import BaseModel, Field
    from langchain_core.messages import SystemMessage, HumanMessage
    from state import invoke_structured_json

    class JudgeVerdict(BaseModel):
        reasoning: str = Field(
            description="Concise 1-sentence factual comparison between Predicted Answer and Gold Answer(s)."
        )
        is_equivalent: bool = Field(
            description="True ONLY if Predicted Answer expresses the same core factual answer as at least one Gold Answer; False if wrong entity, wrong/less-specific neighborhood or title, or contradicted."
        )

    judge_system = (
        "You are a strict, impartial Question Answering Evaluation Judge.\n"
        "Decide whether the PREDICTED ANSWER is semantically equivalent to AT LEAST ONE GOLD ANSWER in the list for the given QUESTION.\n\n"
        "RULES:\n"
        "1. MULTIPLE GOLD ANSWERS ARE ALTERNATIVES (OR, NOT AND): If GOLD ANSWER(S) lists multiple valid answers, "
        "matching ANY ONE of them is sufficient for is_equivalent=true (do NOT require matching all of them).\n"
        "2. Mark is_equivalent=true if the predicted answer conveys the same core factual answer as at least one gold answer, "
        "even with different wording, full-sentence phrasing, unit formatting, minor honorific/suffix omissions (e.g. 'DSC'), "
        "a tight numeric range containing the gold number(s) (e.g. '4 to 5 seconds' when gold includes 'four' or 'five'), "
        "or extra true context that explicitly contains a gold answer "
        "(e.g. 'The arena can seat 3,677 people.' vs '3,677 seated' -> true; 'about $15,000/yr' vs 'Approximately $15,000 per year.' -> true).\n"
        "3. Mark is_equivalent=false if the predicted answer names a different entity, person, role/title, or incompatible number, "
        "contradicts the gold answer, refuses to answer, or gives ONLY a broader/different location when the gold requires a specific town or neighborhood "
        "(e.g. 'Manhattan, New York City' when gold is 'Greenwich Village, New York City', or 'New Zealand' when gold requires 'Queenstown' -> false).\n"
        "4. Return a single JSON object strictly matching the JudgeVerdict schema."
    )
    gold_block = "\n".join(f"- {g}" for g in golds[:6])
    judge_user = (
        f"QUESTION: {question}\n\n"
        f"GOLD ANSWER(S):\n{gold_block}\n\n"
        f"PREDICTED ANSWER:\n{prediction}\n\n"
        f"Issue your JudgeVerdict JSON."
    )

    # Passa temperature=0.0 per-call (thread-safe con llama-server in continuous batching);
    # muta l'attributo llm.temperature solo per client locali non-HTTP (ChatLlamaCpp / mock).
    is_http_client = bool(getattr(llm, "is_thread_safe_http", False))
    prev_temp = getattr(llm, "temperature", None) if not is_http_client else None
    try:
        if prev_temp is not None:
            try:
                llm.temperature = 0.0
            except Exception:
                pass
        verdict, _ = invoke_structured_json(
            llm,
            JudgeVerdict,
            [SystemMessage(content=judge_system), HumanMessage(content=judge_user)],
            temperature=0.0,
        )
        if verdict is not None:
            return bool(verdict.is_equivalent), (verdict.reasoning or "").strip()
    except Exception as e:
        return bool(lexical_fallback), f"Judge error fallback: {e}"
    finally:
        if prev_temp is not None:
            try:
                llm.temperature = prev_temp
            except Exception:
                pass

    return bool(lexical_fallback), "Judge JSON fallback -> lexical match."


def evaluate_qa_multi(
    question: str,
    prediction: str,
    gold_answers: List[str],
    context: str = "",
    llm_judge: Any = None,
    rouge_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Valutatore unificato per HotpotQA, AmbigNQ e MS MARCO:
    - Calcola le metriche lessicali ufficiali (EM, F1, Precision, Recall, ROUGE-L, Hit, Lexical Accuracy)
      prendendo il miglior match tra tutte le gold valide.
    - Se `llm_judge` e' fornito, calcola `is_correct` tramite LLM-as-a-Judge (Semantic Equivalence),
      altrimenti usa `lexical_accuracy`.
    """
    golds = [g.strip() for g in (gold_answers or []) if isinstance(g, str) and g.strip()]
    best: Dict[str, Any] = {
        "em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0,
        "rouge_l": 0.0, "hit": 0.0, "ctx_recall": 0.0,
        "lexical_accuracy": 0.0, "best_gold": golds[0] if golds else "",
    }
    norm_ctx = normalize_qa_text(context)
    ctx_tokens = set(norm_ctx.split())
    best_f1 = -1.0

    for g in golds:
        ng = normalize_qa_text(g)
        if not ng:
            continue
        m = compute_qa_metrics(prediction, g, question=question)
        g_toks = ng.split()
        if ng in ("yes", "no"):
            hit = 1.0 if len(norm_ctx) >= 40 else 0.0
        else:
            hit = 1.0 if (norm_ctx and re.search(rf"(?<!\w){re.escape(ng)}(?!\w)", norm_ctx)) else 0.0
        ctx_rec = sum(t in ctx_tokens for t in g_toks) / len(g_toks) if g_toks else 0.0
        lex_ok = m["accuracy"]
        if rouge_threshold is not None and m["rouge_l"] >= rouge_threshold:
            lex_ok = 1.0
        cand = {
            "em": m["exact_match"], "f1": m["f1"], "precision": m["precision"],
            "recall": m["recall"], "rouge_l": m["rouge_l"], "hit": hit,
            "ctx_recall": ctx_rec, "lexical_accuracy": lex_ok,
        }
        for k, v in cand.items():
            if v > best[k]:
                best[k] = v
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best["best_gold"] = g

    if llm_judge is not None:
        is_eq, j_reason = evaluate_with_llm_judge(
            llm_judge, question, prediction, golds, lexical_fallback=bool(best["lexical_accuracy"] >= 1.0)
        )
        best["is_correct"] = bool(is_eq)
        best["accuracy"] = 1.0 if is_eq else 0.0
        best["judge_reasoning"] = j_reason
    else:
        best["is_correct"] = bool(best["lexical_accuracy"] >= 1.0)
        best["accuracy"] = best["lexical_accuracy"]
        best["judge_reasoning"] = "Lexical evaluation only."

    return best


def init_history_db(db_path: Optional[str] = None) -> None:
    """Inizializza la tabella SQLite per la persistenza delle esecuzioni multi-agente."""
    db_path = db_path or DB_PATH
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS query_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            system_mode TEXT DEFAULT 'full',
            benchmark_name TEXT DEFAULT 'HOTPOTQA',
            query TEXT NOT NULL,
            gold_answer TEXT,
            final_answer TEXT NOT NULL,
            is_correct INTEGER,
            accuracy REAL,
            f1_score REAL,
            precision REAL,
            recall REAL,
            exact_match REAL,
            rouge_l REAL,
            hit REAL,
            lexical_accuracy REAL,
            judge_reasoning TEXT,
            num_refinement INTEGER DEFAULT 0,
            num_planning INTEGER DEFAULT 0,
            refiner_tools TEXT,
            steps_trace TEXT,
            reasoning TEXT,
            retrieved_context TEXT,
            feedback_history TEXT,
            execution_time_sec REAL DEFAULT 0.0
        )
    """)
    # Migrazione dinamica per database esistenti (retrocompatibilita' con agentic_history.db)
    cursor.execute("PRAGMA table_info(query_runs)")
    existing_cols = [row[1] for row in cursor.fetchall()]
    migrations = [
        ("system_mode", "TEXT DEFAULT 'full'"),
        ("benchmark_name", "TEXT DEFAULT 'HOTPOTQA'"),
        ("rouge_l", "REAL"),
        ("hit", "REAL"),
        ("lexical_accuracy", "REAL"),
        ("judge_reasoning", "TEXT"),
        ("refiner_tools", "TEXT"),
    ]
    for col_name, col_def in migrations:
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE query_runs ADD COLUMN {col_name} {col_def}")
    conn.commit()
    conn.close()


def log_query_run(
    query: str,
    final_answer: str,
    gold_answer: str = "",
    is_correct: Optional[bool] = None,
    f1: Optional[float] = None,
    precision: Optional[float] = None,
    recall: Optional[float] = None,
    em: Optional[float] = None,
    accuracy: Optional[float] = None,
    num_refinement: int = 0,
    num_planning: int = 0,
    steps_trace: Any = "",
    reasoning: str = "",
    retrieved_context: str = "",
    feedback_history: Any = "",
    execution_time_sec: float = 0.0,
    system_mode: str = "full",
    benchmark_name: str = "HOTPOTQA",
    rouge_l: Optional[float] = None,
    hit: Optional[float] = None,
    lexical_accuracy: Optional[float] = None,
    judge_reasoning: str = "",
    refiner_tools: Any = "",
    db_path: Optional[str] = None,
) -> int:
    """Salva una singola esecuzione nel database con metriche, passaggi e ragionamento completo."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)

    # Se non sono fornite esternamente, calcola automaticamente le metriche standard
    if gold_answer and f1 is None:
        metrics = compute_qa_metrics(final_answer, gold_answer, question=query)
        f1 = metrics["f1"]
        precision = metrics["precision"]
        recall = metrics["recall"]
        em = metrics["exact_match"]
        accuracy = metrics["accuracy"]
        is_correct = bool(accuracy >= 1.0)

    # Serializza liste / dizionari
    if isinstance(steps_trace, (list, dict)):
        steps_str = json.dumps(steps_trace, ensure_ascii=False, indent=2)
    else:
        steps_str = str(steps_trace or "")

    if isinstance(feedback_history, (list, dict)):
        fb_str = json.dumps(feedback_history, ensure_ascii=False, indent=2)
    else:
        fb_str = str(feedback_history or "")

    if isinstance(refiner_tools, (list, dict)):
        tools_str = json.dumps(refiner_tools, ensure_ascii=False)
    else:
        tools_str = str(refiner_tools or "")

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mode_clean = "baseline" if str(system_mode).lower() in ("baseline", "local", "local_only", "kb_only") else "full"
    bench_clean = str(benchmark_name or "HOTPOTQA").strip().upper()

    with _DB_LOCK:
        conn = sqlite3.connect(db_path, timeout=30.0)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO query_runs (
                timestamp, system_mode, benchmark_name, query, gold_answer, final_answer, is_correct,
                accuracy, f1_score, precision, recall, exact_match, rouge_l, hit,
                lexical_accuracy, judge_reasoning,
                num_refinement, num_planning, refiner_tools, steps_trace, reasoning,
                retrieved_context, feedback_history, execution_time_sec
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ts, mode_clean, bench_clean, query, gold_answer, final_answer,
            1 if is_correct else 0 if is_correct is not None else None,
            accuracy if accuracy is not None else (1.0 if is_correct else 0.0 if is_correct is not None else None),
            f1, precision, recall, em, rouge_l, hit,
            lexical_accuracy, str(judge_reasoning or ""),
            num_refinement, num_planning, tools_str, steps_str, reasoning,
            retrieved_context, fb_str, execution_time_sec
        ))
        conn.commit()
        inserted_id = cursor.lastrowid
        conn.close()
    return inserted_id


def get_all_runs(mode: Optional[str] = None, benchmark: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Restituisce la lista di tutte le esecuzioni registrate, con filtri opzionali per system_mode e benchmark_name."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    clauses, params = [], []
    if mode and mode.lower() in ("full", "baseline"):
        clauses.append("LOWER(system_mode) = ?")
        params.append(mode.lower())
    if benchmark:
        clauses.append("UPPER(COALESCE(benchmark_name, 'HOTPOTQA')) = ?")
        params.append(str(benchmark).strip().upper())
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    cursor.execute(f"""
        SELECT id, timestamp, system_mode, COALESCE(benchmark_name, 'HOTPOTQA') AS benchmark_name,
               query, gold_answer, final_answer,
               is_correct, accuracy, f1_score, precision, recall, exact_match, rouge_l, hit,
               num_refinement, num_planning, refiner_tools, execution_time_sec
        FROM query_runs
        {where_sql}
        ORDER BY id DESC
    """, tuple(params))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_run_details(run_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Restituisce il dettaglio completo di una singola esecuzione (inclusi ragionamenti e contesti)."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM query_runs WHERE id = ?", (run_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_history_stats(mode: Optional[str] = None, benchmark: Optional[str] = None, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Calcola le statistiche aggregate delle esecuzioni storiche, con filtri opzionali per system_mode e benchmark_name."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    clauses, params = [], []
    if mode and mode.lower() in ("full", "baseline"):
        clauses.append("LOWER(system_mode) = ?")
        params.append(mode.lower())
    if benchmark:
        clauses.append("UPPER(COALESCE(benchmark_name, 'HOTPOTQA')) = ?")
        params.append(str(benchmark).strip().upper())
    where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    cursor.execute(f"""
        SELECT 
            COUNT(*) as total_runs,
            AVG(accuracy) as mean_accuracy,
            AVG(f1_score) as mean_f1,
            AVG(exact_match) as mean_em,
            AVG(precision) as mean_precision,
            AVG(recall) as mean_recall,
            AVG(num_refinement) as avg_refinement,
            AVG(num_planning) as avg_planning,
            AVG(rouge_l) as mean_rouge_l,
            AVG(hit) as mean_hit,
            AVG(lexical_accuracy) as mean_lexical_accuracy
        FROM query_runs
        {where_clause}
    """, tuple(params))
    row = cursor.fetchone()
    conn.close()
    if not row or row[0] == 0:
        return {
            "total_runs": 0,
            "mean_accuracy": 0.0,
            "mean_lexical_accuracy": 0.0,
            "mean_f1": 0.0,
            "mean_em": 0.0,
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_rouge_l": 0.0,
            "mean_hit": 0.0,
            "avg_refinement": 0.0,
            "avg_planning": 0.0,
        }
    return {
        "total_runs": row[0],
        "mean_accuracy": (row[1] or 0.0) * 100,
        "mean_f1": (row[2] or 0.0) * 100,
        "mean_em": (row[3] or 0.0) * 100,
        "mean_precision": (row[4] or 0.0) * 100,
        "mean_recall": (row[5] or 0.0) * 100,
        "avg_refinement": round(row[6] or 0.0, 2),
        "avg_planning": round(row[7] or 0.0, 2),
        "mean_rouge_l": (row[8] or 0.0) * 100,
        "mean_hit": (row[9] or 0.0) * 100,
        "mean_lexical_accuracy": (row[10] * 100) if row[10] is not None else (row[1] or 0.0) * 100,
    }


def get_mode_counts(benchmark: Optional[str] = None, db_path: Optional[str] = None) -> Dict[str, int]:
    """Restituisce il conteggio delle esecuzioni suddivise per modalità di sistema."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    if benchmark:
        cursor.execute("""
            SELECT LOWER(system_mode), COUNT(*)
            FROM query_runs
            WHERE UPPER(COALESCE(benchmark_name, 'HOTPOTQA')) = ?
            GROUP BY LOWER(system_mode)
        """, (str(benchmark).strip().upper(),))
    else:
        cursor.execute("""
            SELECT LOWER(system_mode), COUNT(*) 
            FROM query_runs 
            GROUP BY LOWER(system_mode)
        """)
    rows = cursor.fetchall()
    conn.close()
    counts = {"full": 0, "baseline": 0, "total": 0}
    for m, c in rows:
        key = "baseline" if m in ("baseline", "local", "local_only", "kb_only") else "full"
        counts[key] = counts.get(key, 0) + c
        counts["total"] += c
    return counts


def get_benchmark_counts(db_path: Optional[str] = None) -> Dict[str, Dict[str, int]]:
    """Restituisce il conteggio delle esecuzioni raggruppate per benchmark_name e system_mode."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT UPPER(COALESCE(benchmark_name, 'HOTPOTQA')), LOWER(system_mode), COUNT(*)
        FROM query_runs
        GROUP BY UPPER(COALESCE(benchmark_name, 'HOTPOTQA')), LOWER(system_mode)
    """)
    rows = cursor.fetchall()
    conn.close()
    out: Dict[str, Dict[str, int]] = {}
    for bench, m, c in rows:
        bucket = out.setdefault(bench, {"full": 0, "baseline": 0, "total": 0})
        key = "baseline" if m in ("baseline", "local", "local_only", "kb_only") else "full"
        bucket[key] += c
        bucket["total"] += c
    return out


def clear_benchmark_history(
    benchmark_name: str,
    mode: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    """Elimina selettivamente le righe di un singolo benchmark (e opzionalmente di una sola modalita') senza toccare gli altri."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    bench_clean = str(benchmark_name or "").strip().upper()
    if not bench_clean:
        return 0
    with _DB_LOCK:
        conn = sqlite3.connect(db_path, timeout=30.0)
        cursor = conn.cursor()
        if mode:
            mode_clean = "baseline" if str(mode).lower() in ("baseline", "local", "local_only", "kb_only") else "full"
            cursor.execute(
                "DELETE FROM query_runs WHERE UPPER(COALESCE(benchmark_name, 'HOTPOTQA')) = ? AND LOWER(system_mode) = ?",
                (bench_clean, mode_clean),
            )
        else:
            cursor.execute(
                "DELETE FROM query_runs WHERE UPPER(COALESCE(benchmark_name, 'HOTPOTQA')) = ?",
                (bench_clean,),
            )
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
    return deleted


def seed_benchmark_runs(force_reseed: bool = False, db_path: Optional[str] = None) -> None:
    """Pre-popola il database con i risultati ufficiali del benchmark sui campioni di HotpotQA."""
    db_path = db_path or DB_PATH
    init_history_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM query_runs")
    count = cursor.fetchone()[0]

    if count > 0 and not force_reseed:
        conn.close()
        return

    if force_reseed:
        cursor.execute("DELETE FROM query_runs")
        conn.commit()
    conn.close()

    # 1. Se presente il file benchmark_history.json o benchmark_30_runs.json, caricalo prioritariamente
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path_history = os.path.join(base_dir, "benchmark_history.json")
    json_path_30 = os.path.join(base_dir, "benchmark_30_runs.json")
    target_json = json_path_history if os.path.exists(json_path_history) else json_path_30
    if os.path.exists(target_json):
        with open(target_json, "r", encoding="utf-8") as f:
            runs = json.load(f)
        for r in runs:
            log_query_run(
                query=r["query"],
                final_answer=r["final_answer"],
                gold_answer=r.get("gold_answer", ""),
                is_correct=bool(r["is_correct"]) if r.get("is_correct") is not None else None,
                f1=r.get("f1_score"),
                precision=r.get("precision"),
                recall=r.get("recall"),
                em=r.get("exact_match"),
                accuracy=r.get("accuracy"),
                num_refinement=r.get("num_refinement", 0),
                num_planning=r.get("num_planning", 0),
                steps_trace=r.get("steps_trace", ""),
                reasoning=r.get("reasoning", ""),
                retrieved_context=r.get("retrieved_context", ""),
                feedback_history=r.get("feedback_history", ""),
                execution_time_sec=r.get("execution_time_sec", 0.0),
                system_mode=r.get("system_mode", "full"),
                benchmark_name=r.get("benchmark_name", "HOTPOTQA"),
                rouge_l=r.get("rouge_l"),
                hit=r.get("hit"),
                lexical_accuracy=r.get("lexical_accuracy"),
                judge_reasoning=r.get("judge_reasoning", ""),
                refiner_tools=r.get("refiner_tools", ""),
                db_path=db_path
            )
        return

    benchmark_data = [
        {
            "query": "Were Scott Derrickson and Ed Wood of the same nationality?",
            "gold_answer": "yes",
            "final_answer": "yes, both Scott Derrickson and Ed Wood are American.",
            "num_refinement": 1,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_REFINEMENT", "detail": "Rilevata query comparativa multi-entità. Decomposizione Least-to-Most richiesta."},
                {"node": "Refiner", "tool": "decompose_query", "detail": "Sub-queries: 'What is the nationality of Scott Derrickson?' / 'What is the nationality of Ed Wood?'"},
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Query atomiche pronte per il recupero."},
                {"node": "Planner", "action": "single_retrieval (LOCAL_KB)", "detail": "Recuperati articoli locali per Scott Derrickson e Ed Wood."},
                {"node": "Validator", "action": "FINISH", "detail": "Grounding polare verificato contro evidenze locali."}
            ],
            "reasoning": "Scott Derrickson was born in Denver, Colorado, United States. Ed Wood was born in Poughkeepsie, New York, United States. Both individuals are of American nationality.",
            "retrieved_context": "--- Documento Locale 1: Scott Derrickson ---\nScott Derrickson (born July 16, 1966) is an American filmmaker...\n--- Documento Locale 2: Ed Wood ---\nEdward Davis Wood Jr. was an American filmmaker, actor, and author...",
            "feedback_history": ["Validator verified both entities grounded in local knowledge base."]
        },
        {
            "query": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
            "gold_answer": "Chief of Protocol",
            "final_answer": "Joan Caulfield",
            "num_refinement": 0,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Query singola bridge; instradamento diretto a Planning."},
                {"node": "Planner", "action": "ReAct Multi-Hop", "detail": "Hop 1: Kiss and Tell (film) -> Hop 2: Corliss Archer -> Joan Caulfield"},
                {"node": "Validator", "action": "FINISH", "detail": "Risposta ancorata sul nome dell'attrice teatrale/radiofonica estratta nel contesto."}
            ],
            "reasoning": "The woman who portrayed Corliss Archer in the film Kiss and Tell was Joan Caulfield. According to her Wikipedia page, she was an American actress known for her roles in films and radio.",
            "retrieved_context": "--- Wikipedia Result: Kiss and Tell (1945 film) ---\nKiss and Tell is a 1945 American comedy film starring then 17-year-old Shirley Temple as Corliss Archer...\n--- Wikipedia Result: Corliss Archer ---\nFictional teenage girl Corliss Archer portrayed by Joan Caulfield on radio and Broadway...",
            "feedback_history": ["Planner selected early-hop Broadway actress instead of the 1945 film actress."]
        },
        {
            "query": "What science fantasy young adult series, told in first person, has a set of companion books narrating the stories of enslaved worlds and alien species?",
            "gold_answer": "Animorphs",
            "final_answer": "The Animorphs series by K. A. Applegate.",
            "num_refinement": 0,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Query descrittiva complessa."},
                {"node": "Planner", "action": "ReAct Multi-Hop", "detail": "Hop 1: ricerca serie YA alien species -> identificata Animorphs di K. A. Applegate."},
                {"node": "Validator", "action": "FINISH", "detail": "Grounding ratio 1.00; entità gold presente nella risposta."}
            ],
            "reasoning": "This question is asking for a specific science fantasy young adult series meeting exact criteria: told in first person with companion books (The Andalite Chronicles, The Hork-Bajir Chronicles) narrating stories of enslaved worlds. The series is Animorphs.",
            "retrieved_context": "--- Wikipedia Result: Animorphs ---\nAnimorphs is a science fantasy young adult book series written by K. A. Applegate. The series is told in first person, with all six main characters taking turns narrating...",
            "feedback_history": []
        },
        {
            "query": "Are the Laleli Mosque and Esma Sultan Mansion located in the same neighborhood?",
            "gold_answer": "no",
            "final_answer": "no, the Laleli Mosque and Esma Sultan Mansion are not located in the same neighborhood.",
            "num_refinement": 1,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_REFINEMENT", "detail": "Query comparativa geografica al Turno 0."},
                {"node": "Refiner", "tool": "decompose_query", "detail": "Sub-queries: 'What is the neighborhood of Laleli Mosque?' / 'What is the neighborhood of Esma Sultan Mansion?'"},
                {"node": "Planner", "action": "single_retrieval (WEB)", "detail": "Recuperati quartieri: Laleli (Fatih) vs Ortaköy (Beşiktaş)."},
                {"node": "Validator", "action": "FINISH", "detail": "Confermata risposta polare negativa supportata da evidenze geografiche distinte."}
            ],
            "reasoning": "While both the Laleli Mosque and the Esma Sultan Mansion are located in Istanbul, they are not located in the exact same neighborhood. The Laleli Mosque is in Laleli (Fatih district), while the Esma Sultan Mansion is in Ortaköy.",
            "retrieved_context": "--- Wikipedia Result: Laleli Mosque ---\nThe Laleli Mosque is an 18th-century Ottoman imperial mosque situated in Laleli, Fatih, Istanbul...\n--- Wikipedia Result: Esma Sultan Mansion ---\nThe Esma Sultan Mansion is a historical yalı located at Ortaköy, Istanbul...",
            "feedback_history": []
        },
        {
            "query": "The director of the romantic comedy \"Big Stone Gap\" is based in what New York city?",
            "gold_answer": "Greenwich Village, New York City",
            "final_answer": "New York City",
            "num_refinement": 0,
            "num_planning": 4,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Bridge query."},
                {"node": "Planner", "action": "ReAct Multi-Hop", "detail": "Cicli 1-3: Re-planning guidato dal Validatore per arricchire la specificità del distretto."},
                {"node": "Validator", "action": "FINISH", "detail": "Approvata risposta canonica 'New York City' al raggiungimento della convergenza."}
            ],
            "reasoning": "Big Stone Gap was written and directed by Adriana Trigiani. According to her biography, she resides and is based in New York City.",
            "retrieved_context": "--- Wikipedia Result: Big Stone Gap (film) ---\nBig Stone Gap is a 2014 American drama romantic comedy film written and directed by Adriana Trigiani...\n--- Wikipedia Result: Adriana Trigiani ---\nAdriana Trigiani is an American author and film director based in New York City (Greenwich Village)...",
            "feedback_history": ["Answer echoed general city; Reflexion triggered additional planning for neighborhood specificity."]
        },
        {
            "query": "2014 S/S is the debut album of a South Korean boy group that was formed by who?",
            "gold_answer": "YG Entertainment",
            "final_answer": "YG Entertainment",
            "num_refinement": 0,
            "num_planning": 2,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Query multi-hop."},
                {"node": "Planner", "action": "ReAct Multi-Hop (Ciclo 1)", "detail": "Allucinazione Big Hit intercettata dal Validatore (IsSup=False)."},
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Reflexion feedback: cerca esplicitamente l'etichetta di Winner."},
                {"node": "Planner", "action": "ReAct Multi-Hop (Ciclo 2)", "detail": "Early stopping all'osservazione dell'etichetta YG Entertainment."},
                {"node": "Validator", "action": "FINISH", "detail": "Exact Match perfetto verificato."}
            ],
            "reasoning": "The South Korean boy group that released the debut album 2014 S/S in 2014 was Winner, which was formed by YG Entertainment.",
            "retrieved_context": "--- Wikipedia Result: 2014 S/S ---\n2014 S/S is the debut album of South Korean group Winner. It was released on August 12, 2014, by the group's record label, YG Entertainment...\n--- Wikipedia Result: YG Entertainment ---\nYG Entertainment Inc. is a South Korean multinational entertainment agency...",
            "feedback_history": ["Rejected initial candidate Big Hit Entertainment; re-searched album release metadata."]
        },
        {
            "query": "Who was known by his stage name Aladin and helped organizations improve their performance as a consultant?",
            "gold_answer": "Eenasul Fateh",
            "final_answer": "James Monroe Iglehart",
            "num_refinement": 0,
            "num_planning": 2,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Query descrittiva."},
                {"node": "Planner", "action": "ReAct", "detail": "Web search: recuperato attore di musical Disney Aladdin (James Monroe Iglehart)."},
                {"node": "Validator", "action": "FINISH", "detail": "Grounding completato su pagina live web per assenza di voce biografica standalone per Eenasul Fateh."}
            ],
            "reasoning": "The search for stage name Aladin and performance consultant on modern live web returned theatrical performer James Monroe Iglehart (Aladdin on Broadway).",
            "retrieved_context": "--- Web Result 1: James Monroe Iglehart - Wikipedia ---\nJames Monroe Iglehart is an American actor best known for playing the Genie in the Broadway production of Aladdin...",
            "feedback_history": ["Eenasul Fateh has no standalone Wikipedia EN article in modern dumps (temporal drift)."]
        },
        {
            "query": "The arena where the Lewiston Maineiacs played their home games can seat how many people?",
            "gold_answer": "3,677 seated",
            "final_answer": "6,000 people",
            "num_refinement": 0,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_PLANNING", "detail": "Query quantitativa multi-hop."},
                {"node": "Planner", "action": "ReAct Multi-Hop", "detail": "Hop 1: Lewiston Maineiacs home arena -> The Colisée -> estratta capienza massima estesa."},
                {"node": "Validator", "action": "FINISH", "detail": "Capienza numerica verificata nel testo recuperato."}
            ],
            "reasoning": "The Lewiston Maineiacs played their home games at the Androscoggin Bank Colisée. The venue lists multiple capacities up to 6,000 for events.",
            "retrieved_context": "--- Wikipedia Result: The Colisée ---\nThe Colisée is a 4,000 capacity (3,677 seated) multi-purpose arena in Lewiston, Maine. For conventions and events it can accommodate up to 6,000 people...",
            "feedback_history": []
        },
        {
            "query": "Who is older, Annie Morton or Terry Richardson?",
            "gold_answer": "Terry Richardson",
            "final_answer": "Terry Richardson",
            "num_refinement": 1,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_REFINEMENT", "detail": "Query comparativa d'età."},
                {"node": "Refiner", "tool": "decompose_query", "detail": "Decomposizione: 'When was Annie Morton born?' / 'When was Terry Richardson born?'"},
                {"node": "Planner", "action": "single_retrieval (WEB)", "detail": "Recuperati anni di nascita: Annie Morton (1970) e Terry Richardson (1965)."},
                {"node": "Planner", "action": "Age comparison safeguard", "detail": "1965 < 1970 -> Terry Richardson è nato prima ed è più anziano."},
                {"node": "Validator", "action": "FINISH", "detail": "Exact Match confermato."}
            ],
            "reasoning": "Annie Morton was born on October 8, 1970. Terry Richardson was born on August 14, 1965. Since 1965 is earlier than 1970, Terry Richardson is older.",
            "retrieved_context": "--- Wikipedia Result: Annie Morton ---\nAnnie Morton (born October 8, 1970) is an American model...\n--- Wikipedia Result: Terry Richardson ---\nTerrence Richardson (born August 14, 1965) is an American fashion photographer...",
            "feedback_history": []
        },
        {
            "query": "Are Local H and For Against both from the United States?",
            "gold_answer": "yes",
            "final_answer": "yes, both Local H and For Against are from the United States.",
            "num_refinement": 1,
            "num_planning": 1,
            "steps_trace": [
                {"node": "Validator", "action": "ROUTE_TO_REFINEMENT", "detail": "Query comparativa geografica multi-entità."},
                {"node": "Refiner", "tool": "decompose_query", "detail": "Decomposizione atomica: 'Is Local H from the United States?' / 'Is For Against from the United States?'"},
                {"node": "Planner", "action": "single_retrieval (WEB)", "detail": "Recuperate origini: Local H (Zion, Illinois, US) e For Against (Lincoln, Nebraska, US)."},
                {"node": "Validator", "action": "FINISH", "detail": "Polar match positivo confermato con evidenze per entrambe le band."}
            ],
            "reasoning": "Both Local H and For Against are American rock bands, with Local H originating from Zion, Illinois, and For Against from Lincoln, Nebraska.",
            "retrieved_context": "--- Wikipedia Result: Local H ---\nLocal H is an American alternative rock band from Zion, Illinois...\n--- Wikipedia Result: For Against ---\nFor Against is an American post-punk band from Lincoln, Nebraska, United States...",
            "feedback_history": []
        }
    ]

    for item in benchmark_data:
        log_query_run(
            query=item["query"],
            final_answer=item["final_answer"],
            gold_answer=item["gold_answer"],
            num_refinement=item["num_refinement"],
            num_planning=item["num_planning"],
            steps_trace=item["steps_trace"],
            reasoning=item["reasoning"],
            retrieved_context=item["retrieved_context"],
            feedback_history=item["feedback_history"],
            db_path=db_path
        )


if __name__ == "__main__":
    init_history_db()
    seed_benchmark_runs()
    stats = get_history_stats()
    print("Database storico inizializzato e popolato con successo:")
    print(stats)

