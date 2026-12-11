"""Extractive RAG explanation agent (Day 4).

NO LLM. NO API key. NO paid or free-tier service.

Every explanation is assembled from fixed templates filled with
numbers computed from the sample, and every statement cites a passage
from corpus/explain_corpus.json. The agent can only name genes that
are in the corpus (the 15 most informative probes and their mapped
symbols); anything else is rejected by validate_explanation().

Retrieval: local sentence-transformers embeddings
(all-MiniLM-L6-v2) over the corpus, with a BM25 fallback when the
embedding model cannot load. Embeddings are cached at
models/explain_embeddings.npz (gitignored build artifact).

Guardrails (from the sketch, unchanged):
- it never invents a gene
- it always cites
- nothing clinical goes out without a human in the loop
  (the limits statement is in every explanation)

Drift is checked by src/drift.py (Day 5): explain() takes an
optional drift dict computed from the aligned sample. When no
drift result is supplied, the drift field reports "not_checked".
"""

import json
import math
import os
import re

import numpy as np

REPO = os.path.join(os.path.dirname(__file__), "..")
CORPUS_PATH = os.path.join(REPO, "corpus", "explain_corpus.json")
EMBED_CACHE = os.path.join(REPO, "models", "explain_embeddings.npz")
EMBED_MODEL = "all-MiniLM-L6-v2"

# Gene-like tokens: Affymetrix probe IDs, e.g. 214812_s_at, 64474_g_at.
_PROBE_RE = re.compile(r"\b\d+_[asx]_at\b|\b\d+_g_at\b")


# ------------------------------------------------------------------ corpus
def load_corpus(path=CORPUS_PATH):
    with open(path) as f:
        corpus = json.load(f)
    by_id = {p["id"]: p for p in corpus["passages"]}
    gene_passages = [p for p in corpus["passages"] if p["kind"] == "gene"]
    allowed_probes = {p["probe"] for p in gene_passages}
    allowed_symbols = {p["symbol"] for p in gene_passages}
    return corpus, by_id, allowed_probes, allowed_symbols


# ------------------------------------------------------------------ retrieval
class Retriever:
    """Embedding retrieval with a BM25 fallback.

    method is "embedding" when sentence-transformers loaded, else
    "bm25". Both rank the same corpus; the fallback is recorded in
    every explanation so the method is never hidden.
    """

    def __init__(self, corpus):
        self.corpus = corpus
        self.passages = corpus["passages"]
        self.texts = [p["title"] + ". " + p["text"] for p in self.passages]
        self.method = "bm25"
        self.model = None
        self.embeddings = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBED_MODEL)
            if os.path.exists(EMBED_CACHE):
                z = np.load(EMBED_CACHE)
                if (z["model"] == EMBED_MODEL
                        and len(z["embeddings"]) == len(self.passages)):
                    self.embeddings = z["embeddings"]
            if self.embeddings is None:
                self.embeddings = self.model.encode(
                    self.texts, normalize_embeddings=True)
                np.savez(EMBED_CACHE, model=EMBED_MODEL,
                         embeddings=self.embeddings)
            self.method = "embedding"
        except Exception as exc:  # noqa: BLE001 - fall back, never crash
            print(f"embeddings unavailable ({exc}); using BM25 fallback",
                  flush=True)
            self.model = None
            self.embeddings = None
        if self.method == "bm25":
            from rank_bm25 import BM25Okapi
            tokenized = [t.lower().split() for t in self.texts]
            self._bm25 = BM25Okapi(tokenized)

    def retrieve(self, query, k=5):
        """Return [(passage, score), ...] best-first, at most k."""
        if self.method == "embedding":
            q = self.model.encode([query], normalize_embeddings=True)[0]
            sims = self.embeddings @ q
            order = np.argsort(-sims)[:k]
            return [(self.passages[i], float(sims[i])) for i in order]
        scores = self._bm25.get_scores(query.lower().split())
        order = np.argsort(-np.asarray(scores))[:k]
        return [(self.passages[i], float(scores[i])) for i in order
                if scores[i] > 0]


# ------------------------------------------------------------------ agent
class Explainer:
    """Builds cited explanations for one prediction."""

    def __init__(self):
        self.corpus, self.by_id, self.allowed_probes, \
            self.allowed_symbols = load_corpus()
        self.retriever = Retriever(self.corpus)
        # F-scores and ranks, from the corpus gene passages' own text
        # are not parsed back; use the v3 metadata as the source.
        meta = json.load(open(os.path.join(
            REPO, "results", "rahi_adaboost_smote_v3.json")))
        self.top15 = [(t["gene"], float(t["f_score"]))
                      for t in meta["top_15_genes"]]
        self.threshold = float(meta["threshold"])

    # -- evidence ----------------------------------------------------
    @staticmethod
    def _deviation(value, median):
        """log2 fold change of value against the training median."""
        if value is None or median is None:
            return None
        try:
            value = float(value)
            median = float(median)
        except (TypeError, ValueError):
            return None
        if value <= 0 or median <= 0 or math.isnan(value):
            return None
        return math.log2(value / median)

    def _evidence_genes(self, gene_values, medians, n=3):
        """Top-n most deviating top-15 probes that have a value.

        Returns [{probe, symbol, value, median, deviation}, ...]
        sorted by |deviation| desc. Only provided values are used;
        imputer-filled genes are never presented as evidence.
        """
        rows = []
        for probe, _f in self.top15:
            if probe not in gene_values:
                continue
            dev = self._deviation(gene_values[probe], medians.get(probe))
            if dev is None:
                continue
            rows.append({
                "probe": probe,
                "symbol": self.by_id[f"gene:{probe}"]["symbol"],
                "value": float(gene_values[probe]),
                "median": float(medians[probe]),
                "deviation": dev,
            })
        rows.sort(key=lambda r: abs(r["deviation"]), reverse=True)
        return rows[:n]

    # -- retrieval with honest fallback -------------------------------
    def _retrieve_or_fetch(self, query, want_id, k=5):
        """Retrieve for query; if want_id is not in the top-k, fetch
        it directly and flag the fallback. Returns
        (passage, score_or_None, used_fallback)."""
        hits = self.retriever.retrieve(query, k=k)
        for passage, score in hits:
            if passage["id"] == want_id:
                return passage, score, False
        return self.by_id[want_id], None, True

    # -- explanation -------------------------------------------------
    @staticmethod
    def _fmt(v):
        """Display a gene value without rounding small values to 0:
        whole numbers when large, 2 decimals when small."""
        return f"{v:.0f}" if v >= 10 else f"{v:.2f}"

    def explain(self, sample_id, p_all, call, gene_values, medians,
                drift=None):
        """gene_values: {probe: value} for the top-15 probes actually
        provided by the user (not imputer-filled). medians: {probe:
        training median}. drift: the drift dict from src/drift.py for
        this sample, or None (drift then reports "not_checked")."""
        statements = []
        fallbacks = []

        # 1. the prediction itself
        _, _, fb = self._retrieve_or_fetch(
            "model recipe decision threshold held-out metrics",
            "model:recipe")
        fallbacks.append(fb)
        statements.append({
            "text": (f"Sample {sample_id} was called {call} with "
                     f"P(ALL) = {p_all:.3f}, "
                     f"{'at or above' if p_all >= self.threshold else 'below'} "
                     f"the {self.threshold} decision threshold."),
            "citations": ["model:recipe"],
        })

        # 2. the evidence: the most deviating genes in this sample,
        # combined into ONE statement so the explanation always has
        # exactly 5 statements (call, evidence, shared signal,
        # how-to-read, limits). Each gene named still carries its own
        # citation to its corpus passage.
        evidence = self._evidence_genes(gene_values, medians)
        if evidence:
            parts = []
            cites = []
            for ev in evidence:
                direction = ("above" if ev["deviation"] > 0 else "below")
                fold = 2.0 ** abs(ev["deviation"])
                _, _, fb = self._retrieve_or_fetch(
                    f"{ev['symbol']} {ev['probe']} gene function expression",
                    f"gene:{ev['probe']}")
                fallbacks.append(fb)
                parts.append(
                    f"{ev['symbol']} (probe {ev['probe']}): "
                    f"{self._fmt(ev['value'])} against a training median of "
                    f"{self._fmt(ev['median'])}, {direction} the median by "
                    f"{fold:.1f}x")
                cites.append(f"gene:{ev['probe']}")
            statements.append({
                "text": ("The strongest evidence in this sample came from "
                         + "; ".join(parts) + "."),
                "citations": cites,
            })
        else:
            statements.append({
                "text": ("No gene values were provided for this sample, "
                         "so no single gene can be named as evidence."),
                "citations": ["reading:how-to-read"],
            })

        # 3. the shared-signal caveat
        _, _, fb = self._retrieve_or_fetch(
            "top genes correlate with each other one shared signal",
            "finding:shared-signal")
        fallbacks.append(fb)
        stats = self.corpus["correlation_stats"]
        statements.append({
            "text": (
                f"These genes move together in the training data "
                f"(pairwise r {stats['min']} to {stats['max']}, mean "
                f"{stats['mean']}), so they are one shared signal, not "
                f"separate independent clues."),
            "citations": ["finding:shared-signal"],
        })

        # 4. how to read it
        statements.append({
            "text": ("The genes named are the model's most informative "
                     "probes, not a diagnosis. The model outputs a "
                     "probability; it does not say why a patient has "
                     "leukaemia."),
            "citations": ["reading:how-to-read"],
        })

        # 5. the limits, in every explanation
        statements.append({
            "text": ("This is a research model, not a medical device. It "
                     "predicts ALL only and misses about 1 in 5 normal "
                     "samples. A human must review this result."),
            "citations": ["model:limits"],
        })

        explanation = {
            "sample_id": sample_id,
            "p_all": round(float(p_all), 4),
            "call": call,
            "threshold": self.threshold,
            "retrieval_method": self.retriever.method,
            "retrieval_fallback_used": any(fallbacks),
            "statements": statements,
            "evidence_genes": [
                {"probe": ev["probe"], "symbol": ev["symbol"],
                 "value": round(ev["value"], 1),
                 "median": round(ev["median"], 1),
                 "log2_fold_change": round(ev["deviation"], 2)}
                for ev in evidence],
            "drift": drift if drift is not None else {
                "status": "not_checked",
                "note": ("No drift result was supplied for this "
                         "sample."),
            },
        }
        violations = validate_explanation(explanation, self.by_id,
                                          self.allowed_probes,
                                          self.allowed_symbols)
        if violations:
            raise ValueError(
                "explanation failed validation: " + "; ".join(violations))
        return explanation


# ------------------------------------------------------------------ validation
def validate_explanation(explanation, by_id, allowed_probes,
                         allowed_symbols):
    """Fail-closed checks. Returns a list of violations (empty = OK).

    - every statement has at least one citation, and every citation
      id exists in the corpus
    - every probe id or gene symbol named in the text is in the corpus
    """
    violations = []
    sample_id = str(explanation.get("sample_id", ""))
    for i, st in enumerate(explanation.get("statements", [])):
        text = st.get("text", "")
        cites = st.get("citations", [])
        if not cites:
            violations.append(f"statement {i} has no citation")
        for cid in cites:
            if cid not in by_id:
                violations.append(
                    f"statement {i} cites unknown passage {cid}")
        for probe in _PROBE_RE.findall(text):
            if probe not in allowed_probes:
                violations.append(
                    f"statement {i} names unknown probe {probe}")
        # gene symbols are all-caps tokens; the sample id (e.g.
        # GSM330047) and ALL are not genes and are skipped.
        scan = text.replace(sample_id, " ") if sample_id else text
        for word in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", scan):
            if word in ("ALL",):
                continue
            if word not in allowed_symbols:
                violations.append(
                    f"statement {i} names unknown gene symbol {word}")
    return violations
