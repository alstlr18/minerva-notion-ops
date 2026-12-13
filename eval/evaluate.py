"""Offline Evaluation Harness: Compare v1_baseline vs v2_guardrail against Ground Truth.

Usage:
    python eval/evaluate.py --gt eval/ground_truth/월든2.json --run runs/<run>.json
    python eval/evaluate.py --gt eval/ground_truth/월든2.json --baseline runs/<v1>.json --v2 runs/<v2>.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Set

from minerva_ops.models import RunState
from minerva_ops.pipeline import load_run_state
from minerva_ops.postprocess import are_duplicate_quotes, normalize_for_compare


@dataclass
class EvalScore:
    book_title: str
    mode: str
    topic_tp: int
    topic_fp: int
    topic_fn: int
    quote_tp: int
    quote_fp: int
    quote_fn: int
    quarantined_count: int
    merged_duplicates: int
    extraction_seconds: float
    estimated_cost_usd: float

    @property
    def topic_precision(self) -> float:
        return self.topic_tp / max(1, self.topic_tp + self.topic_fp)

    @property
    def topic_recall(self) -> float:
        return self.topic_tp / max(1, self.topic_tp + self.topic_fn)

    @property
    def quote_precision(self) -> float:
        return self.quote_tp / max(1, self.quote_tp + self.quote_fp)

    @property
    def quote_recall(self) -> float:
        return self.quote_tp / max(1, self.quote_tp + self.quote_fn)

    @property
    def quote_f1(self) -> float:
        p, r = self.quote_precision, self.quote_recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _topic_matches(pred: str, gold: str) -> bool:
    np, ng = normalize_for_compare(pred), normalize_for_compare(gold)
    if not np or not ng:
        return False
    if np == ng or np in ng or ng in np:
        return True
    return SequenceMatcher(None, np, ng).ratio() >= 0.78


def evaluate_run(gt_path: Path, run_state: RunState) -> EvalScore:
    """Compute exact topic & quote Precision / Recall / F1 against a Ground Truth JSON."""
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_topics_by_member: Dict[str, List[str]] = gt.get("topics_by_member", {})
    gt_quotes: List[str] = gt.get("quotes", [])

    # 1. Discussion topic evaluation (if included in GT)
    topic_tp = topic_fp = topic_fn = 0
    if gt_topics_by_member:
        pred_map = {
            s.member_name: s.discussion_topics
            for s in run_state.submissions
            if s.include_in_publish
        }
        all_members = set(gt_topics_by_member.keys()) | set(pred_map.keys())
        for member in all_members:
            golds = gt_topics_by_member.get(member, [])
            preds = pred_map.get(member, [])
            matched_gold: Set[int] = set()
            for p in preds:
                found = None
                for idx, g in enumerate(golds):
                    if idx not in matched_gold and _topic_matches(p, g):
                        found = idx
                        break
                if found is not None:
                    matched_gold.add(found)
                    topic_tp += 1
                else:
                    topic_fp += 1
            topic_fn += len(golds) - len(matched_gold)

    # 2. Quote evaluation (selected/approved quotes only)
    pred_quotes = [q.text for q in run_state.quotes if q.selected]
    matched_gt_quotes: Set[int] = set()
    quote_tp = quote_fp = 0
    for pq in pred_quotes:
        found = None
        for idx, gq in enumerate(gt_quotes):
            if idx not in matched_gt_quotes and are_duplicate_quotes(pq, gq):
                found = idx
                break
        if found is not None:
            matched_gt_quotes.add(found)
            quote_tp += 1
        else:
            quote_fp += 1
    quote_fn = len(gt_quotes) - len(matched_gt_quotes)

    return EvalScore(
        book_title=gt.get("book_title", run_state.book_title),
        mode=run_state.mode,
        topic_tp=topic_tp,
        topic_fp=topic_fp,
        topic_fn=topic_fn,
        quote_tp=quote_tp,
        quote_fp=quote_fp,
        quote_fn=quote_fn,
        quarantined_count=run_state.metrics.quarantined_quote_count,
        merged_duplicates=run_state.metrics.merged_duplicate_count,
        extraction_seconds=run_state.metrics.extraction_seconds,
        estimated_cost_usd=run_state.metrics.estimated_cost_usd,
    )


def format_markdown_report(scores: List[EvalScore]) -> str:
    """Format one or more EvalScore objects into a clean Markdown benchmark table."""
    lines = [
        "| 도서 | 모드 | 발제문 정밀도 | 발제문 재현율 | 인용구 정밀도 | 인용구 재현율 | 인용구 F1 | 오탐(FP) | 자동격리 | 중복병합 | 소요(s) | 비용($) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scores:
        lines.append(
            f"| {s.book_title} | `{s.mode}` | "
            f"{s.topic_precision:.1%} ({s.topic_tp}/{s.topic_tp + s.topic_fp}) | "
            f"{s.topic_recall:.1%} ({s.topic_tp}/{s.topic_tp + s.topic_fn}) | "
            f"{s.quote_precision:.1%} ({s.quote_tp}/{s.quote_tp + s.quote_fp}) | "
            f"{s.quote_recall:.1%} ({s.quote_tp}/{s.quote_tp + s.quote_fn}) | "
            f"{s.quote_f1:.1%} | {s.quote_fp} | {s.quarantined_count} | "
            f"{s.merged_duplicates} | {s.extraction_seconds:.1f} | ${s.estimated_cost_usd:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extracted RunState against Ground Truth")
    parser.add_argument("--gt", type=Path, required=True, help="Ground truth JSON path")
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="One or more RunState JSON paths")
    args = parser.parse_args()

    scores = [evaluate_run(args.gt, load_run_state(p)) for p in args.run]
    print(format_markdown_report(scores))


if __name__ == "__main__":
    main()
