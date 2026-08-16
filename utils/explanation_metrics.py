"""
Explanation quality metrics beyond lexical faithfulness.
ROUGE-L is implemented locally (no extra package).
BERTScore is optional (bert-score package).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


def _lcs_length(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    n, m = len(a), len(b)
    # rolling DP for memory
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[m]


def rouge_l_f1(hypothesis: str, reference: str) -> float:
    """ROUGE-L F1 between hypothesis and a single reference string."""
    hyp = _tokenize(hypothesis)
    ref = _tokenize(reference)
    if not hyp or not ref:
        return 0.0
    lcs = _lcs_length(hyp, ref)
    prec = lcs / len(hyp)
    rec = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def rouge_l_against_evidence(explanation: str, evidence_texts: List[str]) -> float:
    """Max ROUGE-L F1 of explanation vs each evidence chunk (and joined evidence)."""
    if not explanation:
        return 0.0
    refs = list(evidence_texts or [])
    if refs:
        refs.append(" ".join(refs))
    if not refs:
        return 0.0
    return max(rouge_l_f1(explanation, r) for r in refs)


def bertscore_f1(
    explanations: List[str],
    references: List[str],
    model_type: str = "distilbert-base-uncased",
    device: Optional[str] = None,
) -> Optional[float]:
    """
    Mean BERTScore F1. Returns None if bert-score is unavailable.
    references[i] should be the joined evidence for explanations[i].
    """
    if not explanations or not references:
        return None
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        return None
    # Pad lengths
    n = min(len(explanations), len(references))
    hyps = explanations[:n]
    refs = [r if r.strip() else "empty" for r in references[:n]]
    kwargs = {"model_type": model_type, "verbose": False, "lang": "en"}
    if device:
        kwargs["device"] = device
    try:
        _p, _r, f1 = bert_score_fn(hyps, refs, **kwargs)
        return float(f1.mean().item())
    except Exception:
        return None


def explanation_quality_bundle(
    explanation: str,
    evidence_texts: List[str],
    lexical_faithfulness: float,
) -> Dict[str, float]:
    """Bundle metrics for one explanation."""
    joined = " ".join(evidence_texts or [])
    out = {
        "lexical_faithfulness": float(lexical_faithfulness),
        "rouge_l_f1": float(rouge_l_against_evidence(explanation, evidence_texts)),
        "rouge_l_vs_joined": float(rouge_l_f1(explanation, joined)),
    }
    return out
