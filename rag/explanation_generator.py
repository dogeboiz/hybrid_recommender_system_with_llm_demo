"""
RAG explanation pipeline with FAISS retrieval + grounded LLM generation.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np


class ExplanationGenerator:
    """
    Retrieval-Augmented Generation for recommendation explanations:
      1) Index metadata/review chunks in FAISS
      2) Retrieve top-k evidence for (user history + candidate item)
      3) Generate explanation with a causal LM, constrained to evidence
         (falls back to a grounded template if generation is unfaithful)
    """

    def __init__(
        self,
        encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        generator_name: str = "gpt2",
        device: str = "cpu",
        use_generator: bool = True,
        rag_top_k: int = 5,
        max_new_tokens: int = 80,
    ):
        self.device = device
        self.use_generator = use_generator
        self.rag_top_k = rag_top_k
        self.encoder_name = encoder_name
        self.generator_name = generator_name
        self.max_new_tokens = max_new_tokens

        self._encoder = None
        self._tokenizer = None
        self._generator = None
        self._index = None

        self.chunks: List[str] = []
        self.chunk_meta: List[Dict] = []
        self.item_contexts: Dict[str, str] = {}
        self.user_profiles: Dict[int, str] = {}

    def _ensure_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.encoder_name, device=self.device)
        return self._encoder

    def _ensure_generator(self):
        if not self.use_generator:
            return None, None
        if self._generator is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.generator_name)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._generator = AutoModelForCausalLM.from_pretrained(self.generator_name)
            self._generator.to(self.device)
            self._generator.eval()
        return self._tokenizer, self._generator

    def add_item_context(self, item_id: int, context: str, item_type: str = "movie"):
        key = f"{item_type}_{item_id}"
        self.item_contexts[key] = context
        self.add_chunk(context, {"item_id": item_id, "item_type": item_type, "kind": "item"})

    def add_user_profile(self, user_id: int, profile: str):
        self.user_profiles[user_id] = profile

    def add_chunk(self, text: str, meta: Optional[Dict] = None):
        text = (text or "").strip()
        if len(text) < 8:
            return
        self.chunks.append(text[:1000])
        self.chunk_meta.append(meta or {})

    def build_index(self, batch_size: int = 64):
        """Encode all chunks and build a FAISS IndexFlatIP (cosine via L2-norm)."""
        if not self.chunks:
            self._index = None
            return
        import faiss

        encoder = self._ensure_encoder()
        embs = encoder.encode(
            self.chunks,
            convert_to_numpy=True,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(self.chunks) > 200,
        ).astype(np.float32)
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        self._index = index
        self._chunk_embs = embs

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Tuple[str, float, Dict]]:
        top_k = top_k or self.rag_top_k
        if self._index is None or not self.chunks:
            return []
        encoder = self._ensure_encoder()
        q = encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        scores, idxs = self._index.search(q, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append((self.chunks[idx], float(score), self.chunk_meta[idx]))
        return results

    def retrieve_for_recommendation(
        self,
        user_id: int,
        item_id: int,
        item_type: str = "movie",
        liked_summaries: Optional[List[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        user_ctx = self.user_profiles.get(user_id, "")
        item_key = f"{item_type}_{item_id}"
        item_ctx = self.item_contexts.get(item_key, f"{item_type} {item_id}")
        liked = " ".join(liked_summaries or [])[:400]
        query = (
            f"User interests: {user_ctx}. Liked: {liked}. "
            f"Candidate {item_type}: {item_ctx}"
        )
        hits = self.retrieve(query)
        if item_key in self.item_contexts:
            hits = [
                (self.item_contexts[item_key], 1.0, {"item_id": item_id, "kind": "item"})
            ] + hits
        seen = set()
        unique = []
        for text, score, meta in hits:
            key = text[:80]
            if key in seen:
                continue
            seen.add(key)
            unique.append((text, score, meta))
        return unique[: self.rag_top_k]

    @staticmethod
    def _short_label(text: str, max_len: int = 72) -> str:
        """Prefer 'Title (year)' / first clause; strip long genre dumps."""
        text = (text or "").strip()
        if not text:
            return ""
        # Drop trailing "Genres: ..." for display
        if ". Genres:" in text:
            text = text.split(". Genres:")[0].strip()
        elif " Genres:" in text:
            text = text.split(" Genres:")[0].strip()
        # Avoid splitting on '.' inside titles like "Mr. Smith"; only cut at ". "
        if ". " in text and not text.rstrip().endswith(")"):
            head = text.split(". ", 1)[0].strip()
            if len(head) >= 8:
                text = head
        if len(text) <= max_len:
            return text
        # Prefer cut at space; never leave a dangling '('
        cut = text[:max_len].rsplit(" ", 1)[0] or text[:max_len]
        cut = cut.rstrip(" ,;:(")
        return cut

    @staticmethod
    def _extract_genres(text: str) -> List[str]:
        m = re.search(r"Genres:\s*([A-Za-z0-9|\-\s]+)", text or "")
        if not m:
            return []
        return [g.strip() for g in m.group(1).split("|") if g.strip()]

    def _build_prompt(
        self,
        item_type: str,
        rating_score: float,
        evidence_texts: List[str],
        liked_summaries: Optional[List[str]] = None,
        reason: Optional[str] = None,
    ) -> str:
        citations = "\n".join(
            f"[{i+1}] {self._short_label(t, 100)}"
            for i, t in enumerate(evidence_texts[: self.rag_top_k])
        )
        liked = "; ".join(self._short_label(x, 60) for x in (liked_summaries or [])[:3])
        hint = f" Focus on: {reason}." if reason else ""
        return (
            f"Write exactly 1-2 short sentences explaining why this {item_type} "
            f"is recommended. Use ONLY the listed evidence titles/genres. "
            f"Do not invent titles, years, or plots that are not listed.\n"
            f"User liked: {liked or 'N/A'}\n"
            f"Evidence:\n{citations}\n"
            f"Explanation:{hint}"
        )

    def _template_explanation(
        self,
        item_type: str,
        evidence_texts: List[str],
        liked_summaries: Optional[List[str]] = None,
    ) -> str:
        liked_labels = [
            self._short_label(x, 48) for x in (liked_summaries or [])[:2] if x
        ]
        # Candidate is usually first evidence entry (prepended in retrieve)
        candidate = self._short_label(evidence_texts[0], 64) if evidence_texts else ""
        support = [
            self._short_label(t, 64)
            for t in evidence_texts[1:4]
            if self._short_label(t, 64)
        ]
        genres: List[str] = []
        for t in evidence_texts[:3]:
            for g in self._extract_genres(t):
                if g not in genres:
                    genres.append(g)
        genre_bit = f" Shared genres include {', '.join(genres[:4])}." if genres else ""

        if liked_labels and candidate:
            support_bit = (
                f" Related evidence: {', '.join(support)}." if support else ""
            )
            return (
                f"Recommended because it fits titles you liked "
                f"({', '.join(liked_labels)}), and matches retrieved metadata "
                f"for {candidate}.{genre_bit}{support_bit}"
            ).strip()
        if candidate:
            return (
                f"Recommended from collaborative ranking with grounded metadata "
                f"for {candidate}.{genre_bit}"
            ).strip()
        return (
            f"Recommended this {item_type} from collaborative and content signals "
            f"with retrieved catalogue evidence."
        )

    def _generate_with_llm(self, prompt: str) -> str:
        import torch

        tokenizer, model = self._ensure_generator()
        if model is None:
            return ""
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=480)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        if "Explanation:" in text:
            llm_text = text.split("Explanation:")[-1].strip()
        else:
            llm_text = text[len(prompt) :].strip()
        # Keep first 2 sentences; drop prompt echoes / citation dumps
        parts = re.split(r"(?<=[.!?])\s+", llm_text)
        cleaned = " ".join(parts[:2]).strip()
        cleaned = re.sub(r"\s*\[\d+\]\s*", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[:320]

    def _llm_looks_clean(self, llm_text: str, evidence_texts: List[str]) -> bool:
        """Reject GPT-2 style hallucinations / prompt dumps for qualitative demos."""
        if not llm_text or len(llm_text) < 20:
            return False
        low = llm_text.lower()
        if any(
            bad in low
            for bad in (
                "evidence:",
                "user liked",
                "write exactly",
                "additionally:",
                "legend of zelda",
                "http",
            )
        ):
            return False
        # Require at least one evidence token (len>=4) to appear
        ev_tokens = set()
        for t in evidence_texts:
            for w in re.findall(r"[a-zA-Z]{4,}", t.lower()):
                ev_tokens.add(w)
        if not ev_tokens:
            return False
        hits = sum(1 for w in ev_tokens if w in low)
        return hits >= max(2, min(4, len(ev_tokens) // 8))

    def _generate_text(
        self,
        prompt: str,
        evidence_texts: Optional[List[str]] = None,
        item_type: str = "movie",
        liked_summaries: Optional[List[str]] = None,
    ) -> Tuple[str, str]:
        """
        Returns (explanation, mode) where mode in {template, llm}.
        Prefer a clean grounded template; accept LLM only when short and faithful.
        Never concatenate noisy hybrid dumps (hurts qualitative demos).
        """
        evidence_texts = evidence_texts or []
        grounded = self._template_explanation(item_type, evidence_texts, liked_summaries)
        if not self.use_generator:
            return grounded, "template"
        try:
            llm_text = self._generate_with_llm(prompt)
            if not llm_text or not self._llm_looks_clean(llm_text, evidence_texts):
                return grounded, "template"
            f_llm = self.faithfulness_score(llm_text, evidence_texts)
            f_tpl = self.faithfulness_score(grounded, evidence_texts)
            # Accept LLM only when competitive with the clean template
            if f_llm >= max(0.20, f_tpl * 0.75) and len(llm_text) <= 280:
                return llm_text, "llm"
            return grounded, "template"
        except Exception:
            return grounded, "template"

    def generate_explanation(
        self,
        user_id: int,
        item_id: int,
        rating_score: float,
        item_type: str = "movie",
        liked_summaries: Optional[List[str]] = None,
        reason: Optional[str] = None,
    ) -> Dict:
        evidence = self.retrieve_for_recommendation(
            user_id, item_id, item_type, liked_summaries
        )
        evidence_texts = [t for t, _, _ in evidence]
        prompt = self._build_prompt(
            item_type, rating_score, evidence_texts, liked_summaries, reason
        )
        explanation, mode = self._generate_text(
            prompt,
            evidence_texts=evidence_texts,
            item_type=item_type,
            liked_summaries=liked_summaries,
        )
        faithfulness = self.faithfulness_score(explanation, evidence_texts)
        return {
            "explanation": explanation,
            "evidence": evidence_texts,
            "evidence_scores": [float(s) for _, s, _ in evidence],
            "faithfulness": faithfulness,
            "generation_mode": mode,
            "generator": self.generator_name if self.use_generator else None,
        }

    @staticmethod
    def faithfulness_score(explanation: str, evidence_texts: List[str]) -> float:
        """Lexical faithfulness: fraction of evidence tokens (len>=4) in explanation."""
        if not evidence_texts or not explanation:
            return 0.0
        expl = explanation.lower()
        tokens = set()
        for t in evidence_texts:
            for w in re.findall(r"[a-zA-Z]{4,}", t.lower()):
                tokens.add(w)
        if not tokens:
            return 0.0
        hit = sum(1 for w in tokens if w in expl)
        return hit / len(tokens)

    def explain_hybrid_recommendation(
        self,
        user_id: int,
        item_id: int,
        cf_score: float,
        semantic_score: float,
        item_type: str = "movie",
        liked_summaries: Optional[List[str]] = None,
    ) -> Dict:
        if semantic_score > 0.7:
            reason = "strong semantic match to your interests"
        elif cf_score > 0.0:
            reason = "users with similar tastes interacted with this item"
        else:
            reason = "combined collaborative and content signals"
        result = self.generate_explanation(
            user_id,
            item_id,
            rating_score=0.7 * cf_score + 0.3 * semantic_score,
            item_type=item_type,
            liked_summaries=liked_summaries,
            reason=reason,
        )
        result["cf_score"] = cf_score
        result["semantic_score"] = semantic_score
        return result


class SimpleExplanationGenerator:
    """Template-only fallback (no LLM / no FAISS)."""

    def __init__(self):
        self.item_contexts: Dict[int, str] = {}

    def add_item_context(self, item_id: int, context: str, item_type: str = "movie"):
        self.item_contexts[item_id] = context

    def build_index(self):
        return

    def generate_explanation(
        self,
        user_id: int,
        item_id: int,
        rating_score: float,
        item_type: str = "movie",
        **kwargs,
    ) -> Dict:
        ctx = self.item_contexts.get(item_id, "")
        text = f"Recommended {item_type} (score={rating_score:.2f})."
        if ctx:
            text += f" About: {ctx[:200]}"
        return {
            "explanation": text,
            "evidence": [ctx] if ctx else [],
            "faithfulness": 1.0 if ctx else 0.0,
            "generation_mode": "template",
        }
