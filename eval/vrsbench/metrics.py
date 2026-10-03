"""
SatQuery AI — VRSBench Captioning Metrics Module
Implements official captioning metrics:
- BLEU (BLEU-1, BLEU-2, BLEU-3, BLEU-4, Papineni et al., 2002)
- CIDEr (Consensus-based Image Description Evaluation, Vedantam et al., 2015)
- Secondary diagnostics (length ratio, vocabulary diversity, distinct n-grams)
"""

import math
import re
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict


def tokenize(text: str) -> List[str]:
    """
    Standard word-level tokenizer for caption evaluation.
    Lowercases and splits on whitespace and punctuation tokens.
    """
    if not text:
        return []
    # Lowercase and split on non-alphanumeric, keeping words
    tokens = re.findall(r"\b\w+\b", text.lower())
    return tokens


def get_ngrams(tokens: List[str], n: int) -> Counter:
    """Extract n-grams and return their frequency counter."""
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))


def compute_bleu(
    hypotheses: List[str],
    references: List[List[str]],
    max_order: int = 4,
    smooth: bool = True
) -> Dict[str, float]:
    """
    Computes corpus-level BLEU-1 through BLEU-4 scores following Papineni et al. (2002).
    
    Args:
        hypotheses: List of candidate prediction strings.
        references: List of lists of reference strings (one or more per candidate).
        max_order: Maximum n-gram order (typically 4).
        smooth: Whether to apply smoothing (Chen & Cherry smoothing method 1) to avoid zero scores.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"Length mismatch: {len(hypotheses)} hypotheses vs {len(references)} references.")

    total_hyp_len = 0
    total_ref_len = 0
    clipped_counts = [0] * max_order
    hyp_counts = [0] * max_order

    for hyp, refs in zip(hypotheses, references):
        hyp_toks = tokenize(hyp)
        ref_toks_list = [tokenize(r) for r in refs if r]
        if not ref_toks_list:
            continue

        hyp_len = len(hyp_toks)
        total_hyp_len += hyp_len

        # Closest reference length for brevity penalty
        closest_ref_len = min(len(r) for r in ref_toks_list)
        min_diff = abs(hyp_len - closest_ref_len)
        for r in ref_toks_list:
            diff = abs(hyp_len - len(r))
            if diff < min_diff:
                min_diff = diff
                closest_ref_len = len(r)
        total_ref_len += closest_ref_len

        for n in range(1, max_order + 1):
            hyp_ngrams = get_ngrams(hyp_toks, n)
            hyp_counts[n - 1] += sum(hyp_ngrams.values())

            # Max frequency across references
            max_ref_counts = Counter()
            for r in ref_toks_list:
                r_ngrams = get_ngrams(r, n)
                for ng, cnt in r_ngrams.items():
                    max_ref_counts[ng] = max(max_ref_counts[ng], cnt)

            # Clipped counts
            for ng, cnt in hyp_ngrams.items():
                clipped_counts[n - 1] += min(cnt, max_ref_counts[ng])

    # Compute precisions
    precisions = []
    for n in range(max_order):
        if hyp_counts[n] == 0:
            p = 0.0
        else:
            p = clipped_counts[n] / float(hyp_counts[n])
        precisions.append(p)

    # Brevity penalty
    if total_hyp_len == 0:
        bp = 0.0
    elif total_hyp_len < total_ref_len:
        bp = math.exp(1.0 - (float(total_ref_len) / float(total_hyp_len)))
    else:
        bp = 1.0

    # Individual and cumulative BLEU scores
    results = {}
    for n in range(1, max_order + 1):
        order_precisions = precisions[:n]
        # Smoothing if precision is 0
        log_precisions = []
        for p in order_precisions:
            if p > 0:
                log_precisions.append(math.log(p))
            elif smooth:
                log_precisions.append(math.log(1e-7))
            else:
                log_precisions.append(float("-inf"))

        if any(lp == float("-inf") for lp in log_precisions):
            score = 0.0
        else:
            avg_log_p = sum(log_precisions) / float(n)
            score = bp * math.exp(avg_log_p) * 100.0

        results[f"BLEU-{n}"] = round(score, 2)
        results[f"p_{n}"] = round(precisions[n - 1] * 100.0, 2)

    results["brevity_penalty"] = round(bp, 4)
    results["total_hyp_tokens"] = total_hyp_len
    results["total_ref_tokens"] = total_ref_len
    return results


def compute_cider(
    hypotheses: List[str],
    references: List[List[str]],
    n_order: int = 4,
    sigma: float = 6.0
) -> Dict[str, Any]:
    """
    Computes corpus-level CIDEr (Consensus-based Image Description Evaluation)
    score following Vedantam et al. (2015).
    
    Standard COCO / benchmark conventions:
    - n-gram orders 1 to 4 with uniform weight 0.25
    - TF-IDF weighting with document frequencies computed from references
    - Gaussian length penalty between candidate and reference lengths
    - Scaled by 10 (standard CIDEr scaling)
    """
    num_samples = len(hypotheses)
    if num_samples != len(references):
        raise ValueError(f"Mismatch: {num_samples} hypotheses vs {len(references)} references.")

    # 1. Compute document frequencies (DF) for each n-gram across all references
    df_counters = [Counter() for _ in range(n_order)]
    total_docs = num_samples

    for refs in references:
        for n in range(1, n_order + 1):
            sample_ngrams = set()
            for r in refs:
                r_toks = tokenize(r)
                sample_ngrams.update(get_ngrams(r_toks, n).keys())
            for ng in sample_ngrams:
                df_counters[n - 1][ng] += 1

    # 2. Compute CIDEr score per sample
    sample_cider_scores = []
    order_scores = [[] for _ in range(n_order)]

    for hyp, refs in zip(hypotheses, references):
        hyp_toks = tokenize(hyp)
        ref_toks_list = [tokenize(r) for r in refs if r]
        if not ref_toks_list:
            sample_cider_scores.append(0.0)
            continue

        hyp_len = len(hyp_toks)
        n_scores = []

        for n in range(1, n_order + 1):
            hyp_ngrams = get_ngrams(hyp_toks, n)
            hyp_tot = sum(hyp_ngrams.values())

            # Compute TF-IDF vector for hypothesis
            vec_hyp = {}
            for ng, cnt in hyp_ngrams.items():
                tf = cnt / float(hyp_tot) if hyp_tot > 0 else 0.0
                df = df_counters[n - 1].get(ng, 0)
                idf = math.log(max(1.0, float(total_docs) / float(df))) if df > 0 else 0.0
                vec_hyp[ng] = tf * idf

            norm_hyp = math.sqrt(sum(v * v for v in vec_hyp.values()))

            ref_sims = []
            for r_toks in ref_toks_list:
                r_len = len(r_toks)
                r_ngrams = get_ngrams(r_toks, n)
                r_tot = sum(r_ngrams.values())

                vec_ref = {}
                for ng, cnt in r_ngrams.items():
                    tf = cnt / float(r_tot) if r_tot > 0 else 0.0
                    df = df_counters[n - 1].get(ng, 0)
                    idf = math.log(max(1.0, float(total_docs) / float(df))) if df > 0 else 0.0
                    vec_ref[ng] = tf * idf

                norm_ref = math.sqrt(sum(v * v for v in vec_ref.values()))

                # Dot product
                dot_prod = sum(vec_hyp.get(ng, 0.0) * vec_ref.get(ng, 0.0) for ng in set(vec_hyp) & set(vec_ref))
                denom = (norm_hyp * norm_ref)
                cos_sim = (dot_prod / denom) if denom > 0 else 0.0

                # Length penalty
                len_penalty = math.exp(-((hyp_len - r_len) ** 2) / (2.0 * sigma * sigma))
                ref_sims.append(cos_sim * len_penalty)

            # Average over references for this order
            order_sim = sum(ref_sims) / float(len(ref_sims)) if ref_sims else 0.0
            n_scores.append(order_sim)
            order_scores[n - 1].append(order_sim)

        # Average over all 4 n-gram orders and multiply by 10 (standard CIDEr scaling)
        sample_cider = (sum(n_scores) / float(n_order)) * 10.0
        sample_cider_scores.append(sample_cider)

    corpus_cider = (sum(sample_cider_scores) / float(len(sample_cider_scores))) if sample_cider_scores else 0.0
    cider_breakdown = {
        f"CIDEr-{n+1}": round((sum(order_scores[n]) / float(len(order_scores[n]))) * 10.0, 3) if order_scores[n] else 0.0
        for n in range(n_order)
    }

    return {
        "CIDEr": round(corpus_cider, 3),
        "CIDEr_breakdown": cider_breakdown,
        "sample_scores": sample_cider_scores
    }


def compute_captioning_diagnostics(
    hypotheses: List[str],
    references: List[List[str]]
) -> Dict[str, Any]:
    """
    Computes auxiliary linguistic and distribution diagnostics:
    - Mean hypothesis length
    - Mean reference length
    - Length ratio
    - Vocabulary size
    - Distinct-1 and Distinct-2 ratios
    - Empty / malformed prediction counts
    """
    total = len(hypotheses)
    hyp_lengths = [len(tokenize(h)) for h in hypotheses]
    ref_lengths = [len(tokenize(r[0])) if r and r[0] else 0 for r in references]

    mean_hyp = sum(hyp_lengths) / float(total) if total > 0 else 0.0
    mean_ref = sum(ref_lengths) / float(total) if total > 0 else 0.0
    ratio = (mean_hyp / mean_ref) if mean_ref > 0 else 0.0

    all_unigrams = []
    all_bigrams = []
    empty_count = 0

    for h in hypotheses:
        toks = tokenize(h)
        if not toks:
            empty_count += 1
        all_unigrams.extend(toks)
        for i in range(len(toks) - 1):
            all_bigrams.append((toks[i], toks[i + 1]))

    distinct_1 = len(set(all_unigrams)) / float(len(all_unigrams)) if all_unigrams else 0.0
    distinct_2 = len(set(all_bigrams)) / float(len(all_bigrams)) if all_bigrams else 0.0

    return {
        "mean_hypothesis_tokens": round(mean_hyp, 1),
        "mean_reference_tokens": round(mean_ref, 1),
        "length_ratio": round(ratio, 3),
        "vocabulary_size": len(set(all_unigrams)),
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "empty_prediction_count": empty_count,
        "empty_prediction_rate": round((empty_count / float(total)) * 100.0, 2) if total > 0 else 0.0,
    }


@dataclass
class VRSBenchCaptionResult:
    benchmark: str
    split: str
    checkpoint: str
    sample_count: int
    unique_image_count: int
    bleu_scores: Dict[str, float]
    cider_score: float
    cider_breakdown: Dict[str, float]
    diagnostics: Dict[str, Any]
    latency: Dict[str, Any]
    integrity: Dict[str, Any]
    protocol: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
