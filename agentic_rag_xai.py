"""
agentic_rag_xai.py

Agentic wrapper for the Graph RAG (chatbot.py) that provides explainability (XAI)
for each RAG query. The agent intercepts the RAG pipeline, records metadata,
computes lightweight heuristics for confidence and salience, and can optionally
call the LLM to produce a human-friendly explanation.

Usage:
    from chatbot import MedicalRAGChatbot
    from agentic_rag_xai import AgenticRAG

    base_rag = MedicalRAGChatbot()
    agent = AgenticRAG(base_rag)
    answer, explanation = agent.ask_with_explain("Combien de patients dans la base?")

The explanation is a dict with these keys:
 - question: original question
 - cypher_prompt: prompt sent to the cypher-LLM
 - cypher: generated cypher query
 - cypher_valid: boolean if cypher executed without exception
 - records_sample: up to N records returned
 - n_records: total records returned (int or 0)
 - provenance: what parts of the db were used (labels/properties heuristics)
 - match_terms: important tokens found both in question and results (salience)
 - confidence_score: heuristic 0..1
 - llm_explanation: optional expanded explanation produced by the LLM
 - timestamp: iso timestamp

This file is intentionally dependency-light and uses heuristics for XAI. It
also exposes small helper functions you can adapt to stronger explainers.

"""

from datetime import datetime
import re
import json
import math

# keep imports minimal; rely on the base RAG for Groq/Neo4j access

class AgenticRAG:
    """Agentic wrapper that adds explainability to a base MedicalRAGChatbot.

    Parameters
    ----------
    base_rag : object
        An instance of MedicalRAGChatbot (or any compatible object exposing
        generate_cypher, execute_query, format_context_for_llm, llm)
    enable_llm_explanations : bool
        If True, the agent will ask the LLM to expand a human-friendly
        explanation using the chain-of-things captured. Requires working LLM.
    llm_explain_model : str
        Optional model override if you want a different model for explanations.
    """

    def __init__(self, base_rag, enable_llm_explanations=True, llm_explain_model=None):
        self.base = base_rag
        self.enable_llm_explanations = enable_llm_explanations
        self.llm_model = llm_explain_model

    # --- Utilities -----------------------------------------------------
    def _tokenize(self, text):
        if not text:
            return []
        tokens = re.findall(r"[\w']+", str(text).lower())
        return tokens

    def _score_salience(self, question_tokens, record):
        """Heuristic score: fraction of question tokens appearing in record values."""
        if not record:
            return 0.0
        text = " ".join([str(v) for v in record.values() if v is not None]).lower()
        hits = 0
        for t in set(question_tokens):
            if t in text:
                hits += 1
        return hits / max(1, len(set(question_tokens)))

    def _parse_cypher_labels(self, cypher):
        """Extract label-like tokens from a Cypher query (simple heuristic)."""
        labels = re.findall(r':([A-Za-z0-9_]+)', cypher or '')
        props = re.findall(r'([A-Za-z0-9_]+)\s*[:=]\s*', cypher or '')
        return list(set(labels)), list(set(props))

    def _confidence_from_counts(self, n_records, cypher_ok, salience_avg):
        """Combine simple heuristics into a [0..1] confidence score."""
        score = 0.0
        if cypher_ok:
            score += 0.4
        # more records -> more confidence up to a point
        score += min(0.4, math.log1p(n_records) / 10.0)
        # salience average contributes
        score += 0.2 * salience_avg
        return max(0.0, min(1.0, score))

    # --- Core functionality -------------------------------------------
    def ask_with_explain(self, question, ask_llm_explanation=True, max_record_sample=5):
        """Run the RAG pipeline but capture a rich explanation.

        Returns
        -------
        answer : str
            The textual answer produced by the base RAG.
        explanation : dict
            Structured explainability metadata.
        """
        ts = datetime.utcnow().isoformat() + 'Z'

        # 1) Capture the Cypher generation prompt (best effort: base exposes method)
        cypher_prompt = None
        try:
            # The base.generate_cypher currently builds its own prompt; we can't
            # directly extract the raw prompt without modifying the original
            # class. We'll record a best-effort placeholder showing the question
            cypher_prompt = f"(auto-generated prompt using question: {question})"
            cypher = self.base.generate_cypher(question)
        except Exception as e:
            cypher = None
            cypher_ok = False
            explanation = {
                'question': question,
                'cypher_prompt': cypher_prompt,
                'cypher': cypher,
                'cypher_valid': cypher_ok,
                'error': str(e),
                'timestamp': ts
            }
            return (None, explanation)

        # 2) Execute the query and capture results & any execution errors
        try:
            results = self.base.execute_query(cypher)
            cypher_ok = results is not None
        except Exception as e:
            results = None
            cypher_ok = False
            explanation = {
                'question': question,
                'cypher_prompt': cypher_prompt,
                'cypher': cypher,
                'cypher_valid': cypher_ok,
                'error': str(e),
                'timestamp': ts
            }
            return (None, explanation)

        # Normalize results to list
        results = results or []
        n_records = len(results)

        # 3) Compute salience and provenance heuristics
        q_tokens = self._tokenize(question)
        saliences = [self._score_salience(q_tokens, r) for r in results[:max_record_sample]]
        salience_avg = float(sum(saliences) / max(1, len(saliences))) if saliences else 0.0
        labels, props = self._parse_cypher_labels(cypher or '')

        # simple provenance: which labels/properties appeared
        provenance = {
            'labels_in_query': labels,
            'props_in_query': props,
            'n_records': n_records
        }

        # 4) Prepare a compact sample of records for the explanation
        records_sample = []
        for r in results[:max_record_sample]:
            # keep small printable representation
            small = {k: (v if v is None or isinstance(v, (int, float, str)) else str(v)) for k, v in r.items()}
            records_sample.append(small)

        # 5) Generate the final answer using the RAG (reuse existing ask() behaviour)
        try:
            # call base.ask which will re-run generate_cypher/llm flow; to avoid
            # double cypher generation we could instead call base.generate_medical_response,
            # but for correctness we call ask and let the base produce human answer.
            answer = self.base.ask(question)
        except Exception as e:
            answer = f"(Error generating answer: {e})"

        # 6) Confidence heuristic
        confidence = self._confidence_from_counts(n_records, cypher_ok, salience_avg)

        explanation = {
            'question': question,
            'cypher_prompt': cypher_prompt,
            'cypher': cypher,
            'cypher_valid': cypher_ok,
            'n_records': n_records,
            'records_sample': records_sample,
            'provenance': provenance,
            'match_terms': list(sorted(set([t for t in q_tokens if any(t in str(v).lower() for r in results for v in r.values())]))),
            'salience_avg': salience_avg,
            'confidence_score': round(confidence, 3),
            'timestamp': ts,
        }

        # 7) Optional LLM-based expanded explanation
        if self.enable_llm_explanations and ask_llm_explanation and getattr(self.base, 'llm', None) is not None:
            try:
                # Build a compact prompt for explanation
                llm_prompt = (
                    "Tu es un assistant XAI pour un système RAG médical. "
                    f"Question: {question}\n"
                    f"Requête Cypher: {cypher}\n"
                    f"Nombre de résultats: {n_records}\n"
                    f"Exemples de résultats: {json.dumps(records_sample, ensure_ascii=False)[:1000]}\n"
                    "Explique brièvement (en français): 1) pourquoi cette requête a été générée, "
                    "2) ce que les résultats impliquent, 3) le niveau de confiance et 4) les limitations."
                )

                # allow override of model via self.llm_model if available
                if self.llm_model and hasattr(self.base.llm, '__class__'):
                    # If the base llm wrapper supports model selection, you'd pass it here.
                    # For now we just call the base.llm.invoke
                    pass

                llm_response = self.base.llm.invoke(llm_prompt)
                explanation['llm_explanation'] = llm_response
            except Exception as e:
                explanation['llm_explanation_error'] = str(e)

        return answer, explanation


# --- Small helper: pretty print explanation for console or streamlit -----
def format_explanation_text(expl: dict) -> str:
    lines = []
    lines.append(f"Question: {expl.get('question')}")
    lines.append(f"Timestamp: {expl.get('timestamp')}")
    lines.append('\n-- Requête Cypher générée --')
    lines.append(expl.get('cypher') or '(Aucune requête)')
    lines.append(f"Cypher valide: {expl.get('cypher_valid')}")
    lines.append(f"Nombre d'enregistrements retournés: {expl.get('n_records')}")
    lines.append('\n-- Provenance --')
    lines.append(f"Labels identifiés: {expl.get('provenance', {}).get('labels_in_query')}")
    lines.append(f"Propriétés identifiées: {expl.get('provenance', {}).get('props_in_query')}")
    lines.append('\n-- Salience & confiance --')
    lines.append(f"Mots-clés appariés: {expl.get('match_terms')}")
    lines.append(f"Salience moyenne: {expl.get('salience_avg')}")
    lines.append(f"Score de confiance heuristique: {expl.get('confidence_score')}")
    if 'llm_explanation' in expl:
        lines.append('\n-- Explication augmentée (LLM) --')
        lines.append(expl['llm_explanation'])
    return '\n'.join(lines)


if __name__ == '__main__':
    print("Ce module contient AgenticRAG. Importez-le et fournissez une instance du RAG de base.")
