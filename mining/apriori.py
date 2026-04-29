"""
apriori.py - Frequent itemset mining + association-rule generation,
implemented from first principles. Follows Agrawal & Srikant (1994):
breadth-first level-wise search with the downward-closure (anti-monotone)
pruning rule.

The Skill Miner uses these on the per-resume skill list emitted by the
Skill-Section Agent.
"""

from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from typing import Iterable, List, Dict, Tuple, FrozenSet


def apriori(
    transactions: Iterable[Iterable[str]],
    min_support: float = 0.02,
    max_k: int = 4,
) -> Tuple[int, Dict[int, List[Tuple[FrozenSet[str], float]]]]:
    """
    Returns (n_transactions, L) where L[k] = list of (itemset, support)
    for k-itemsets meeting min_support.
    """
    txns = [frozenset(t) for t in transactions if t]
    n = len(txns)
    if n == 0:
        return 0, {}
    threshold = min_support * n

    # ---- L1: singletons that meet min_support ----
    counts: Dict[str, int] = defaultdict(int)
    for t in txns:
        for item in t:
            counts[item] += 1
    L: Dict[int, List[Tuple[FrozenSet[str], float]]] = {
        1: [(frozenset({i}), c / n) for i, c in counts.items() if c >= threshold]
    }

    # ---- Lk for k >= 2 (level-wise) ----
    k = 2
    while k <= max_k and L.get(k - 1):
        prev = [s for s, _ in L[k - 1]]
        prev_set = set(prev)

        # Candidate generation by self-join + anti-monotone prune
        candidates: List[FrozenSet[str]] = []
        seen_cands: set = set()
        for i in range(len(prev)):
            for j in range(i + 1, len(prev)):
                joined = prev[i] | prev[j]
                if len(joined) != k or joined in seen_cands:
                    continue
                # every (k-1)-subset of `joined` must be in L[k-1]
                if all(frozenset(s) in prev_set for s in combinations(joined, k - 1)):
                    candidates.append(joined)
                    seen_cands.add(joined)

        # Count support of surviving candidates
        cand_counts: Dict[FrozenSet[str], int] = defaultdict(int)
        for t in txns:
            for c in candidates:
                if c.issubset(t):
                    cand_counts[c] += 1

        L[k] = [(c, cand_counts[c] / n) for c in candidates if cand_counts[c] >= threshold]
        if not L[k]:
            break
        k += 1

    return n, L


def association_rules(
    itemsets: Dict[int, List[Tuple[FrozenSet[str], float]]],
    min_confidence: float = 0.5,
) -> List[dict]:
    """
    Generate rules X -> Y from the frequent itemsets, retaining those
    that meet min_confidence. Lift is reported for each rule.
    """
    support: Dict[FrozenSet[str], float] = {
        s: sup for level in itemsets.values() for s, sup in level
    }

    rules: List[dict] = []
    for k, level in itemsets.items():
        if k < 2:
            continue
        for itemset, sup in level:
            items = list(itemset)
            for r in range(1, len(items)):
                for ante in combinations(items, r):
                    ante_set = frozenset(ante)
                    cons_set = itemset - ante_set
                    ante_sup = support.get(ante_set, 0.0)
                    cons_sup = support.get(cons_set, 0.0)
                    if not ante_sup or not cons_set:
                        continue
                    conf = sup / ante_sup
                    if conf < min_confidence:
                        continue
                    lift = conf / cons_sup if cons_sup else float('inf')
                    rules.append({
                        'antecedent': sorted(ante_set),
                        'consequent': sorted(cons_set),
                        'support': round(sup, 4),
                        'confidence': round(conf, 4),
                        'lift': round(lift, 4),
                    })

    rules.sort(key=lambda r: (r['lift'], r['confidence']), reverse=True)
    return rules
