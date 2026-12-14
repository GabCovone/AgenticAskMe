import re
import sys
from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from state import GraphState, invoke_structured_json

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --- COSTANTI DI CONTROLLO DEL CICLO AGENTICO ---
MAX_REFINEMENT = 4
MAX_PLANNING = 4


REFINEMENT_CATEGORIES = {
    "comparative_two_entities",
    "telegraphic_keywords",
    "noisy_or_ambiguous",
}


# --- SCHEMA DI DECISIONE SEMANTICA (SELF-RAG + ADAPTIVE-RAG + REFLEXION) ---
# Nota sull'ordine dei campi: reflection e reasoning precedono i token booleani e next_action
# per garantire Chain-of-Thought prima della decisione durante il campionamento GBNF.
class ValidatorDecision(BaseModel):
    """Semantic validation, Self-RAG critique, and Adaptive-RAG routing decision."""
    reflection: str = Field(
        description="REFLEXION (concise, 1 sentence): Verbal critique of the query structure or past iteration."
    )
    reasoning: str = Field(
        description="CHAIN OF THOUGHT (concise, 1-2 sentences): Step-by-step justification for the query category, relevance, support, and routing."
    )
    query_complexity: Literal[
        "comparative_two_entities",
        "telegraphic_keywords",
        "noisy_or_ambiguous",
        "bridge_or_factual",
        "already_refined",
    ] = Field(
        description=(
            "ADAPTIVE-RAG query category: "
            "'comparative_two_entities' ONLY when comparing TWO named entities on a shared trait or ranking them ('Were A and B of the same...?', 'Are A and B both...?', 'Who is older, A or B?'); "
            "'telegraphic_keywords' for short keyword-only search strings without question grammar; "
            "'noisy_or_ambiguous' for conversational filler or under-specified/ambiguous questions missing year/edition/scope; "
            "'bridge_or_factual' for ANY well-formed single-entity, descriptive, or sequential multi-hop bridge question; "
            "'already_refined' when sub-queries were already refined."
        )
    )
    is_context_relevant: bool = Field(
        description="SELF-RAG (IsRel): True if retrieved context contains factual evidence about the target entities."
    )
    is_query_answered: bool = Field(
        description="SELF-RAG (IsSup): True if the proposed answer directly resolves the question and is factually supported by retrieved evidence."
    )
    feedback: str = Field(
        description="Actionable instructions for the next node (e.g. which entity or fact is still missing)."
    )
    next_action: Literal["route_to_refinement", "route_to_planning", "finish"] = Field(
        description="Routing target: 'route_to_refinement' for comparative_two_entities / telegraphic_keywords / noisy_or_ambiguous at Turn 0; 'route_to_planning' for bridge_or_factual / already_refined; 'finish' only after grounded retrieval."
    )


def is_comparative_query(q: str) -> bool:
    """Detects parallel multi-entity comparative queries suited for Least-to-Most decomposition."""
    ql = q.strip().lower()
    if any(w in ql for w in ["same ", "both ", "compare ", "differ", "opposed to"]):
        return True
    if re.search(r"^(?:who|which\b[^,]*)\s+is\s+(?:older|younger|taller|shorter|larger|smaller|bigger|earlier|later)\b.+\bor\b", ql):
        return True
    if re.search(r"^(?:were|are|was|is|did|do|does)\s+.+\s+and\s+.+", ql):
        return True
    return False


def extract_compared_entities(original_query: str) -> list[str]:
    """Extracts the two primary entities in comparative questions (if applicable) to verify complete grounding."""
    clean_q = original_query.strip().rstrip("?").strip()
    patterns = [
        r"^(?:Were|Are|Was|Is)\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)\s+(?:located\s+in\s+the\s+same|in\s+the\s+same|of\s+the\s+same|born\s+in\s+the\s+same|share\s+the\s+same)\b",
        r"^(?:Are|Were|Was|Is|Did)\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)\s+both\b",
        r"^Who is (?:older|younger|taller|larger|bigger),\s*(.+?)\s+or\s+(.+?)$",
    ]
    for pat in patterns:
        m = re.search(pat, clean_q, flags=re.IGNORECASE)
        if m:
            return [m.group(1).strip(), m.group(2).strip()]
    return []


def _has_valid_evidence(context: str) -> bool:
    ctx = (context or "").strip().lower()
    if len(ctx) < 40:
        return False
    has_doc_marker = any(
        m in ctx for m in ("--- wikipedia result", "--- web result", "--- documento locale", "title:", "search result")
    )
    if "nessun risultato" in ctx and not has_doc_marker:
        return False
    return True


def _text_fallback_decision(content_resp: str, evaluating_final_synthesis: bool) -> Optional[ValidatorDecision]:
    """Safe text fallback if a non-GBNF mock/custom LLM returns plain or truncated text."""
    low = content_resp.lower()
    # 1. Estrai prima l'eventuale valore esplicito nei campi JSON (anche se il JSON è stato troncato)
    m_act = re.search(r'"next_action"\s*:\s*"(route_to_refinement|route_to_planning|finish)"', low)
    m_cat = re.search(
        r'"query_complexity"\s*:\s*"(comparative_two_entities|telegraphic_keywords|noisy_or_ambiguous|bridge_or_factual|already_refined)"',
        low,
    )
    act_found = m_act.group(1) if m_act else None
    cat_found = m_cat.group(1) if m_cat else None

    # 2. Altrimenti scegli l'ultima occorrenza esplicita dell'azione nel testo (evita falsi positivi da "do NOT route_to_refinement")
    if not act_found:
        matches = list(re.finditer(r'\b(route_to_refinement|route_to_planning|finish)\b', low))
        if matches:
            act_found = matches[-1].group(1)

    if act_found == "route_to_refinement":
        return ValidatorDecision(
            reflection="Text fallback indicates query refinement.",
            reasoning="Extracted refinement routing intent.",
            query_complexity=cat_found if cat_found in REFINEMENT_CATEGORIES else "comparative_two_entities",
            is_context_relevant=False,
            is_query_answered=False,
            feedback="Refine query before retrieval.",
            next_action="route_to_refinement",
        )
    if act_found == "route_to_planning":
        return ValidatorDecision(
            reflection="Text fallback indicates retrieval planning.",
            reasoning="Extracted planning routing intent.",
            query_complexity=cat_found or "bridge_or_factual",
            is_context_relevant=False,
            is_query_answered=False,
            feedback="Retrieve factual evidence.",
            next_action="route_to_planning",
        )
    if evaluating_final_synthesis and act_found == "finish":
        return ValidatorDecision(
            reflection="Text fallback indicates synthesis evaluation completed.",
            reasoning="Extracted finish intent during final synthesis check.",
            query_complexity="bridge_or_factual",
            is_context_relevant=True,
            is_query_answered=True,
            feedback="Answer verified.",
            next_action="finish",
        )
    return None


# --- NODO VALIDATORE ---
def validator_node(state: GraphState, llm) -> dict:
    num_ref = state.get("num_refinement", 0)
    num_plan = state.get("num_planning", 0)
    print(f"\n[VALIDATOR] Avvio ciclo di valutazione e routing (Ref={num_ref}/{MAX_REFINEMENT}, Plan={num_plan}/{MAX_PLANNING})...")

    query_raw = state.get("current_query", state.get("original_query", ""))
    queries = [q.strip() for q in query_raw.split("\n---\n") if q.strip()]
    if not queries:
        queries = [state.get("original_query", "")]

    context = state.get("retrieved_context", "")
    final_answer = state.get("final_answer", "")
    original_query = state.get("original_query", "")

    evaluating_final_synthesis = bool(final_answer and num_plan > 0)
    if evaluating_final_synthesis:
        print("[VALIDATOR] Valutazione della Proposta Final Answer contro il Contesto (Self-RAG Grounding)...")
        queries = [original_query]
        system_prompt = """You are the Self-RAG Quality Judge and Grounding Evaluator (Asai et al., 2023).
Evaluate whether the PROPOSED FINAL ANSWER is strictly supported by the RETRIEVED EVIDENCE.

EVALUATION RULES:
1. is_context_relevant (IsRel): True if the retrieved evidence contains factual information about the entities in the question.
2. is_query_answered (IsSup):
   - True if the Proposed Final Answer directly answers the question AND every factual claim in it is supported by the Retrieved Evidence.
   - For polar questions (Yes/No): Verify that the yes/no verdict matches the EXACT property requested by the question. If the evidence confirms both entities share the requested property (e.g. both are American / from the United States when asked about 'same nationality', even if born in different cities/states), then 'yes' is True and 'no' is FALSE (contradicted). Conversely, if the evidence shows they differ on the exact requested property (e.g. different neighborhoods when asked about 'same neighborhood'), then 'no' is True.
   - For comparative questions involving two entities, BOTH entities must have supporting facts in the Retrieved Evidence.
   - False if the answer answers with the wrong type of entity (e.g. returns a person's name when asked for a government position or title), repeats the question circularly, or hallucinates facts not in the evidence.
3. next_action:
   - 'finish' when is_query_answered is True.
   - 'route_to_refinement' when is_context_relevant is False (retrieval returned off-topic or wrong-homonym documents due to an ambiguous, noisy, misspelled, or under-specified query) AND Refinement Count = 0, so the Refiner can rewrite and disambiguate the query before searching again.
   - 'route_to_planning' when the retrieved context is relevant to the right entities (IsRel=True) but specific facts are still missing or the answer is unsupported, OR when Refinement Count > 0.

Return a single JSON object conforming strictly to the ValidatorDecision schema."""
    else:
        system_prompt = """You are the Semantic Routing Validator for an Agentic Information Retrieval system implementing Adaptive-RAG (Jeong et al., 2024), Self-RAG (Asai et al., 2023), and Reflexion (Shinn et al., 2023).
Classify the query into `query_complexity` and choose `next_action`.

DECISION ORDER AT TURN 0 (when Refinement Count = 0):
Check rules 1, 2, 3 FIRST before rule 4!
1. 'comparative_two_entities' -> 'route_to_refinement':
   If the question names TWO distinct entities and compares them or checks if they share a property:
   - "Were [Entity A] and [Entity B] of the same [property]?"
   - "Are [Entity A] and [Entity B] located in the same [place]?"
   - "Are [Entity A] and [Entity B] both [property]?"
   - "Who is older / younger / taller / larger, [Entity A] or [Entity B]?"
   CRITICAL: A comparison of two named entities is ALWAYS 'comparative_two_entities', NEVER 'bridge_or_factual'!
2. 'telegraphic_keywords' -> 'route_to_refinement':
   A short keyword-only or fragment search string (typically 2-6 words) with NO full question grammar or missing main verb (e.g. "[topic] [attribute] average", "[concept] definition", "[role] of [character] in [work]").
3. 'noisy_or_ambiguous' -> 'route_to_refinement':
   Choose this when the query benefits from rewriting/disambiguation before retrieval for ANY of these reasons:
   - Typos, broken/missing grammar (e.g. omitted verb like "Who the [role] on [work]?" or topic-first fragment like "[Work] how many [items]...?"), or unexpanded acronyms/abbreviations.
   - Conversational filler or chit-chat (e.g. "Hey, could you please tell me...").
   - Ambiguous or under-specified references that can match multiple distinct entities, franchises, editions, sports, versions, or time periods (e.g. "who is the current [office]?", "who won [show] [N]?" without country/edition, homonymous team/work names, or open questions missing the specific type/version).
4. 'bridge_or_factual' -> 'route_to_planning':
   ONLY when rules 1, 2, 3 do NOT apply: a clean, grammatically complete, unambiguous single-target factual question, descriptive identification question, or sequential multi-hop bridge question with explicit entity names and context (e.g. "What [position] was held by the [person] who [acted] in the [work] [Title]?").
5. 'already_refined' -> 'route_to_planning':
   USE THIS ONLY WHEN Refinement Count > 0 (NEVER when Refinement Count = 0!).

CRITICAL: NEVER choose 'finish' before retrieval (Planning Count = 0).
Return a single JSON object conforming strictly to the ValidatorDecision schema."""

    eval_context = context[:3000] if context else "No context retrieved yet."
    feedbacks = []
    actions = []

    for q_idx, q in enumerate(queries):
        if not evaluating_final_synthesis:
            print(f"[VALIDATOR] Analisi sotto-query {q_idx+1}/{len(queries)}: '{q}'")
            user_prompt = f"""Original User Request: '{original_query}'
Sub-Query under evaluation: '{q}'
Current Retrieved Context:
{eval_context}

Metrics: Refinement Count={num_ref}/{MAX_REFINEMENT}, Planning Count={num_plan}/{MAX_PLANNING}

Issue your ValidatorDecision JSON."""
        else:
            user_prompt = f"""QUESTION: '{original_query}'

RETRIEVED EVIDENCE:
{eval_context}

PROPOSED FINAL ANSWER:
{final_answer}

Metrics: Refinement Count={num_ref}/{MAX_REFINEMENT}, Planning Count={num_plan}/{MAX_PLANNING}

Verify strict factual support and issue your ValidatorDecision JSON."""

        decision_obj = None
        content_resp = ""
        try:
            decision_obj, content_resp = invoke_structured_json(
                llm,
                ValidatorDecision,
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ],
            )
            if decision_obj is None and content_resp:
                decision_obj = _text_fallback_decision(content_resp, evaluating_final_synthesis)
        except Exception as e:
            print(f"[VALIDATOR ERROR] Errore inferenza: {e}")
            decision_obj = None

        # Fallback deterministico di sicurezza (solo se il JSON fallisce completamente)
        if not decision_obj:
            print("[VALIDATOR] Applico fallback deterministico di sicurezza.")
            if evaluating_final_synthesis:
                has_ev = _has_valid_evidence(context)
                decision_obj = ValidatorDecision(
                    reflection="Deterministic evaluation of synthesized answer against retrieved context.",
                    reasoning="Checking answer substance and evidence presence.",
                    query_complexity="bridge_or_factual",
                    is_context_relevant=has_ev,
                    is_query_answered=has_ev,
                    feedback="Answer verified." if has_ev else "Missing supporting evidence in retrieved context.",
                    next_action="finish" if has_ev else ("route_to_planning" if num_plan < MAX_PLANNING else "finish"),
                )
            else:
                comp = is_comparative_query(q) and len(queries) == 1
                next_act = "route_to_refinement" if (num_ref == 0 and num_plan == 0 and comp) else "route_to_planning"
                decision_obj = ValidatorDecision(
                    reflection="Initial routing assessment.",
                    reasoning="Routing based on query structure and retrieval state.",
                    query_complexity="comparative_two_entities" if comp else ("already_refined" if len(queries) > 1 else "bridge_or_factual"),
                    is_context_relevant=bool(context),
                    is_query_answered=False,
                    feedback="Decompose comparative query." if next_act == "route_to_refinement" else "Execute retrieval plan.",
                    next_action=next_act,
                )

        print(f"      [REASONING]: {decision_obj.reasoning[:140]}...")
        print(f"      [SELF-RAG CRITIQUE]: IsRel={decision_obj.is_context_relevant} | IsSup={decision_obj.is_query_answered}")
        print(f"      [ACTION LLM]: {decision_obj.next_action.upper()}")

        act = decision_obj.next_action

        # --- VERIFICA DETERMINISTICA DI GROUNDING SULLA FINAL ANSWER (SELF-RAG) ---
        if evaluating_final_synthesis:
            ans_stripped = final_answer.strip()
            ans_lower = ans_stripped.lower()
            ctx_lower = (context or "").lower()
            ctx_digits_norm = ctx_lower.replace(",", "")
            ans_digits_norm = ans_lower.replace(",", "")

            failure_words = [
                "unable to", "cannot", "don't know", "not enough", "enough information",
                "do not have", "don't have", "no evidence", "not possible", "cannot determine",
                "cannot be determined", "fallback", "errore durante", "not explicitly", "no specific",
                "i do not have", "unknown"
            ]
            # Concise entity/number/polar answers (e.g. 'yes', 'no', 'Novel Series', '15,000 seated') are valid (>=2 chars),
            # whereas echoed questions ending in '?' or failure phrases are rejected.
            is_echoed_question = ans_stripped.endswith("?")
            is_substantive = (
                len(ans_stripped) >= 2
                and not is_echoed_question
                and not any(w in ans_lower for w in failure_words)
            )
            has_evidence = _has_valid_evidence(context)

            # Per domande comparative a 2 entità, verifica che entrambe siano state recuperate nel contesto
            compared_ents = extract_compared_entities(original_query)
            missing_ents = []
            for ent in compared_ents:
                ent_tokens = [t.lower() for t in re.findall(r"\w{3,}", ent)]
                if ent_tokens and not any(tok in ctx_lower for tok in ent_tokens):
                    missing_ents.append(ent)

            # Verifica overlap dei token fattuali della risposta con il contesto
            is_polar_ans = bool(re.match(r"^(?:yes|no)\b", ans_lower))
            stop_ans = {
                "yes", "no", "the", "and", "both", "were", "was", "are", "is", "from", "with",
                "that", "this", "have", "been", "same", "located", "born", "nationality", "older", "younger"
            }
            orig_tokens = set(re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9]{2,}", original_query.lower().replace(",", "")))
            ans_tokens = [
                w for w in re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9]{2,}", ans_digits_norm)
                if w not in stop_ans
            ]
            novel_ans_tokens = [w for w in ans_tokens if w not in orig_tokens]
            is_choice_q = " or " in original_query.lower()
            grounded_tokens = [w for w in ans_tokens if w in ctx_digits_norm]
            grounding_ratio = (len(grounded_tokens) / len(ans_tokens)) if ans_tokens else (1.0 if is_polar_ans and has_evidence else 0.0)

            # Rilevamento risposte circolari che ripetono il nome d'arte della domanda (es. 'Aladdin' per stage name 'Aladin')
            is_echoed_stage_name = False
            m_stage = re.search(r"\bstage name\s+([A-Za-z0-9]+)\b", original_query, flags=re.IGNORECASE)
            if m_stage:
                st_name = m_stage.group(1).lower()
                ans_core = re.sub(r"[^\w]", "", ans_lower)
                st_core = re.sub(r"[^\w]", "", st_name)
                if ans_core.startswith(st_core[:4]) and len(ans_core) <= len(st_core) + 2:
                    is_echoed_stage_name = True

            if not is_substantive or not has_evidence:
                if act == "route_to_refinement" and num_ref == 0 and not decision_obj.is_context_relevant:
                    print("      [SELF-RAG GROUNDING CHECK] Retrieval fuori tema/privo di evidenze con Ref=0: mantengo route_to_refinement.")
                    decision_obj.is_query_answered = False
                    if not decision_obj.feedback:
                        decision_obj.feedback = "Retrieved documents were off-topic or missing evidence. Rewrite and disambiguate the query."
                else:
                    print("      [SELF-RAG GROUNDING CHECK] Risposta elusiva, interrogativa o priva di evidenze. Reindirizzo al Planner.")
                    decision_obj.is_query_answered = False
                    decision_obj.feedback = "Previous answer was empty, interrogative, or lacked retrieved evidence. Retrieve missing facts via web_search."
                    act = "route_to_planning"
            elif missing_ents:
                print(f"      [SELF-RAG GROUNDING CHECK] Evidenze mancanti per entità comparate: {missing_ents}. Reindirizzo al Planner.")
                decision_obj.is_query_answered = False
                decision_obj.feedback = f"Missing retrieved evidence for: {', '.join(missing_ents)}. Search explicitly for {', '.join(missing_ents)}."
                act = "route_to_planning"
            elif is_echoed_stage_name:
                print(f"      [SELF-RAG GROUNDING CHECK] La risposta '{ans_stripped}' ripete solo il nome d'arte invece dell'identità reale. Reindirizzo al Planner.")
                decision_obj.is_query_answered = False
                decision_obj.feedback = f"Answer '{ans_stripped}' merely repeats the stage name. Search for the real identity and name of the person."
                act = "route_to_planning"
            elif not is_polar_ans and ans_tokens and grounding_ratio == 0.0:
                decision_obj.is_query_answered = False
                if act == "route_to_refinement" and num_ref == 0 and not decision_obj.is_context_relevant:
                    print("      [SELF-RAG GROUNDING CHECK] Risposta non supportata su documenti fuori tema (Ref=0): mantengo route_to_refinement.")
                else:
                    print("      [SELF-RAG GROUNDING CHECK] Nessun token della risposta trovato nel contesto recuperato (possibile allucinazione). Reindirizzo al Planner.")
                    decision_obj.feedback = f"Proposed answer '{ans_stripped}' is not grounded in retrieved text. Search for explicit supporting evidence."
                    act = "route_to_planning"
            elif not is_polar_ans and not is_choice_q and not novel_ans_tokens:
                decision_obj.is_query_answered = False
                if act == "route_to_refinement" and num_ref == 0 and not decision_obj.is_context_relevant:
                    print("      [SELF-RAG GROUNDING CHECK] Risposta ripetitiva su documenti fuori tema (Ref=0): mantengo route_to_refinement.")
                else:
                    print("      [SELF-RAG GROUNDING CHECK] La risposta ripete solo parole della domanda senza aggiungere l'entità specifica. Reindirizzo al Planner.")
                    decision_obj.feedback = f"Answer '{ans_stripped}' only repeats words already in the question. Perform Hop 2 search to find the specific missing entity/location."
                    act = "route_to_planning"
            elif is_polar_ans and not missing_ents and has_evidence and decision_obj.is_query_answered and decision_obj.next_action == "finish":
                print(f"      [SELF-RAG GROUNDING CHECK] Risposta polare verificata con evidenze presenti per entrambe le entità.")
                decision_obj.is_query_answered = True
                decision_obj.is_context_relevant = True
                act = "finish"
            elif decision_obj.is_query_answered and (grounding_ratio >= 0.5 or is_polar_ans) and decision_obj.next_action == "finish":
                print(f"      [SELF-RAG GROUNDING CHECK] Risposta verificata e supportata dal contesto (grounding ratio: {grounding_ratio:.2f}).")
                decision_obj.is_context_relevant = True
                act = "finish"
            elif not is_polar_ans and novel_ans_tokens and all(w in ctx_digits_norm for w in novel_ans_tokens) and decision_obj.is_context_relevant and decision_obj.is_query_answered and decision_obj.next_action == "finish":
                print(f"      [SELF-RAG GROUNDING CHECK] Risposta canonica verificata nel contesto (grounding ratio: {grounding_ratio:.2f}).")
                act = "finish"

        # --- ROUTING ADAPTIVE-RAG BASATO SULLA CATEGORIA PREDETTA DALL'LLM ---
        # La classificazione `query_complexity` è prodotta al 100% dall'LLM (nessuna regex):
        # - comparative_two_entities / telegraphic_keywords / noisy_or_ambiguous -> route_to_refinement
        # - bridge_or_factual / already_refined -> route_to_planning
        if num_ref == 0 and num_plan == 0:
            if decision_obj.query_complexity in REFINEMENT_CATEGORIES:
                act = "route_to_refinement"
                print(f"      [ADAPTIVE-RAG ROUTING] Categoria LLM '{decision_obj.query_complexity}': instradamento al Refiner.")
            else:
                act = "route_to_planning"
                print(f"      [ADAPTIVE-RAG ROUTING] Categoria LLM '{decision_obj.query_complexity}': instradamento diretto al Planner.")

        # Guardrail anti-loop: dopo un passaggio al Refiner (con final_answer vuota), vai sempre al Planner
        elif num_ref > 0 and not evaluating_final_synthesis and act != "route_to_planning":
            print("      [POST-REFINEMENT GUARDRAIL] Query già raffinata/decomposta. Instradamento al Planner per il retrieval.")
            act = "route_to_planning"

        # 3. Impedisci finish prematuro senza alcun ciclo di planning (nessuna evidenza recuperata).
        if act == "finish" and num_plan == 0:
            act = "route_to_refinement" if (num_ref == 0 and decision_obj.query_complexity in REFINEMENT_CATEGORIES) else "route_to_planning"
            print(f"      [GUARDRAIL] 'finish' non ammesso prima del retrieval: instradamento verso {act.upper()}.")

        # 4. Regola Self-RAG (IsSup): se non supportata e sotto il limite di planning, torna al Planner
        if act == "finish" and not decision_obj.is_query_answered and num_plan < MAX_PLANNING:
            print("      [SELF-RAG VETO] Risposta non supportata dal contesto (IsSup=False). Reindirizzo al Planner!")
            act = "route_to_planning"

        # 5. Feedback loop Self-RAG -> Refiner (Rewrite-Retrieve-Read + Reflexion):
        # Dopo un ciclo di planning, route_to_refinement e' consentito SOLO una volta (num_ref == 0)
        # quando il retrieval e' risultato fuori tema e siamo sotto MAX_PLANNING; altrimenti si torna al Planner.
        if act == "route_to_refinement" and num_plan > 0:
            if num_ref > 0 or num_plan >= MAX_PLANNING:
                act = "route_to_planning"
            else:
                print("      [SELF-RAG -> REFINER] Retrieval fuori tema/ambiguo: attivo il Refiner per riscrivere/disambiguare la query.")

        # 6. Limiti massimi contro loop infiniti
        if act == "route_to_refinement" and num_ref >= MAX_REFINEMENT:
            print(f"      [LIMIT REACHED] Raggiunto limite refinement ({MAX_REFINEMENT}). Forzo passaggio a planning.")
            act = "route_to_planning"
        elif act == "route_to_planning" and num_plan >= MAX_PLANNING:
            print(f"      [LIMIT REACHED] Raggiunto limite planning ({MAX_PLANNING}). Forzo completamento del grafo.")
            act = "finish"

        actions.append(act)
        if decision_obj.feedback:
            feedbacks.append(f"Validator [{decision_obj.query_complexity}] feedback for '{q}': {decision_obj.feedback}")
            if decision_obj.reflection:
                feedbacks.append(f"Reflection: {decision_obj.reflection}")

    if "route_to_refinement" in actions:
        overall_action = "route_to_refinement"
    elif "route_to_planning" in actions:
        overall_action = "route_to_planning"
    else:
        overall_action = "finish"

    print(f"[VALIDATOR] Instradamento globale verso nodo: {overall_action.upper()}\n")

    state_update = {
        "next_node": overall_action,
        "feedback_history": feedbacks,
    }

    if final_answer and overall_action != "finish":
        print("[VALIDATOR] Final Answer respinta dal controllo Self-RAG. Resetto e chiedo nuova ricerca.")
        state_update["final_answer"] = ""

    return state_update
