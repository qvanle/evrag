#!/usr/bin/env python3
"""Evaluate system accuracy on benchmark queries."""
import json
import logging
from pathlib import Path
from typing import Optional, Dict, List
import statistics
import sys

# Add parent directory to path so imports work from any location
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import config
from src.core.models import UserQuery, QAResult
from src.pipelines import QueryPipeline
from src.services import VectorDBService

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BenchmarkEvaluator:
    """Evaluate system performance on test queries."""

    def __init__(self):
        self.query_pipeline = QueryPipeline()
        self.vector_db = VectorDBService()
        self.results = {
            "total_queries": 0,
            "per_query_metrics": [],
            "aggregate_metrics": {},
        }

    def evaluate_all(self, test_queries_path: str = None):
        """Run evaluation on all test queries."""
        logger.info("=" * 70)
        logger.info("SYSTEM ACCURACY EVALUATION")
        logger.info("=" * 70)

        if test_queries_path is None:
            test_queries_path = Path(config.DATA_DIR) / "benchmarks" / "test_queries.json"

        if not Path(test_queries_path).exists():
            logger.error(f"Test queries file not found: {test_queries_path}")
            logger.info("Run benchmark_generate_queries.py first")
            return None

        # Load test queries
        with open(test_queries_path, "r") as f:
            test_queries = json.load(f)

        logger.info(f"Loaded {len(test_queries)} test queries")

        self.results["total_queries"] = len(test_queries)

        # Evaluate each query
        for idx, test_case in enumerate(test_queries, 1):
            logger.info(f"\n[{idx}/{len(test_queries)}] {test_case['id']}: {test_case['question'][:50]}...")
            self._evaluate_query(test_case)

        # Aggregate metrics
        self._compute_aggregate_metrics()
        self._print_summary()
        self._save_results()

        return self.results

    def _evaluate_query(self, test_case: dict):
        """Evaluate a single query."""
        query_id = test_case["id"]
        question = test_case["question"]
        query_params = test_case["query_params"]
        ground_truth = test_case["ground_truth"]

        try:
            # Create user query
            user_query = UserQuery(
                text=query_params["text"],
                camera_ids=query_params.get("camera_ids"),
                anomaly_only=query_params.get("anomaly_only", False),
            )

            # Run query pipeline
            qa_result = self.query_pipeline.run(user_query)

            # Evaluate frame retrieval
            frame_metrics = self._evaluate_frame_retrieval(
                retrieved_frame_ids=[f.frame_id for f in qa_result.supporting_frames],
                ground_truth_frame_ids=ground_truth["supporting_frame_ids"],
            )

            # Evaluate answer quality
            answer_metrics = self._evaluate_answer(
                generated_answer=qa_result.answer,
                ground_truth=ground_truth,
            )

            # Combined metrics
            system_metrics = {
                "query_id": query_id,
                "category": test_case["category"],
                "difficulty": test_case["difficulty"],
                "frame_metrics": frame_metrics,
                "answer_metrics": answer_metrics,
                "end_to_end": {
                    "both_correct": frame_metrics["f1"] > 0.7 and answer_metrics["keyword_recall"] > 0.7,
                    "frames_correct": frame_metrics["f1"] > 0.7,
                    "answer_correct": answer_metrics["keyword_recall"] > 0.7,
                },
            }

            self.results["per_query_metrics"].append(system_metrics)
            logger.info(f"  Frame F1: {frame_metrics['f1']:.2f} | Answer Keywords: {answer_metrics['keyword_recall']:.2f}")

        except Exception as e:
            logger.error(f"  Evaluation failed: {e}", exc_info=True)
            self.results["per_query_metrics"].append({
                "query_id": query_id,
                "error": str(e)
            })

    def _evaluate_frame_retrieval(self, retrieved_frame_ids: List[str], ground_truth_frame_ids: List[str]) -> Dict:
        """Evaluate frame retrieval accuracy."""
        retrieved_set = set(retrieved_frame_ids)
        truth_set = set(ground_truth_frame_ids)

        tp = len(retrieved_set & truth_set)
        fp = len(retrieved_set - truth_set)
        fn = len(truth_set - retrieved_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def _evaluate_answer(self, generated_answer: str, ground_truth: dict) -> Dict:
        """Evaluate answer quality."""
        expected_keywords = ground_truth.get("expected_answer_keywords", [])

        # Count keyword matches (case-insensitive)
        generated_lower = generated_answer.lower()
        keyword_matches = sum(
            1 for kw in expected_keywords
            if kw.lower() in generated_lower
        )

        keyword_recall = keyword_matches / len(expected_keywords) if expected_keywords else 0.0

        # Length penalty (prefer concise answers)
        answer_words = len(generated_answer.split())
        length_penalty = min(1.0, answer_words / 100)  # Penalize if > 100 words

        quality_score = (keyword_recall + length_penalty) / 2

        return {
            "keyword_recall": keyword_recall,
            "keywords_found": keyword_matches,
            "expected_keywords": len(expected_keywords),
            "answer_length": answer_words,
            "quality_score": quality_score,
        }

    def _compute_aggregate_metrics(self):
        """Compute aggregate statistics across all queries."""
        metrics_list = [m for m in self.results["per_query_metrics"] if "frame_metrics" in m]

        if not metrics_list:
            logger.warning("No valid metrics to aggregate")
            return

        logger.info("\nComputing aggregate metrics...")

        # Frame metrics
        frame_f1_scores = [m["frame_metrics"]["f1"] for m in metrics_list]
        frame_precisions = [m["frame_metrics"]["precision"] for m in metrics_list]
        frame_recalls = [m["frame_metrics"]["recall"] for m in metrics_list]

        # Answer metrics
        answer_keywords = [m["answer_metrics"]["keyword_recall"] for m in metrics_list]
        answer_qualities = [m["answer_metrics"]["quality_score"] for m in metrics_list]

        # System-level
        both_correct = sum(1 for m in metrics_list if m["end_to_end"]["both_correct"])
        frames_only = sum(1 for m in metrics_list if m["end_to_end"]["frames_correct"] and not m["end_to_end"]["answer_correct"])
        answer_only = sum(1 for m in metrics_list if m["end_to_end"]["answer_correct"] and not m["end_to_end"]["frames_correct"])

        self.results["aggregate_metrics"] = {
            "total_evaluated": len(metrics_list),
            "frame_retrieval": {
                "f1_score": {
                    "mean": statistics.mean(frame_f1_scores),
                    "median": statistics.median(frame_f1_scores),
                    "stdev": statistics.stdev(frame_f1_scores) if len(frame_f1_scores) > 1 else 0,
                },
                "precision": {
                    "mean": statistics.mean(frame_precisions),
                    "median": statistics.median(frame_precisions),
                },
                "recall": {
                    "mean": statistics.mean(frame_recalls),
                    "median": statistics.median(frame_recalls),
                },
            },
            "answer_quality": {
                "keyword_recall": {
                    "mean": statistics.mean(answer_keywords),
                    "median": statistics.median(answer_keywords),
                },
                "quality_score": {
                    "mean": statistics.mean(answer_qualities),
                    "median": statistics.median(answer_qualities),
                },
            },
            "system_level": {
                "both_correct": both_correct,
                "frames_only_correct": frames_only,
                "answer_only_correct": answer_only,
                "neither_correct": len(metrics_list) - both_correct - frames_only - answer_only,
                "end_to_end_accuracy": both_correct / len(metrics_list) if metrics_list else 0,
            },
            "by_category": self._metrics_by_category(metrics_list),
            "by_difficulty": self._metrics_by_difficulty(metrics_list),
        }

    def _metrics_by_category(self, metrics_list: List[dict]) -> Dict:
        """Compute metrics grouped by category."""
        categories = {}
        for m in metrics_list:
            category = m.get("category", "unknown")
            if category not in categories:
                categories[category] = []
            categories[category].append(m)

        result = {}
        for category, items in categories.items():
            f1_scores = [m["frame_metrics"]["f1"] for m in items]
            result[category] = {
                "count": len(items),
                "frame_f1_mean": statistics.mean(f1_scores),
                "frame_f1_median": statistics.median(f1_scores),
            }

        return result

    def _metrics_by_difficulty(self, metrics_list: List[dict]) -> Dict:
        """Compute metrics grouped by difficulty."""
        difficulties = {}
        for m in metrics_list:
            difficulty = m.get("difficulty", "unknown")
            if difficulty not in difficulties:
                difficulties[difficulty] = []
            difficulties[difficulty].append(m)

        result = {}
        for difficulty, items in difficulties.items():
            f1_scores = [m["frame_metrics"]["f1"] for m in items]
            result[difficulty] = {
                "count": len(items),
                "frame_f1_mean": statistics.mean(f1_scores),
                "end_to_end_accuracy": sum(1 for m in items if m["end_to_end"]["both_correct"]) / len(items) if items else 0,
            }

        return result

    def _print_summary(self):
        """Print human-readable summary."""
        logger.info("\n" + "=" * 70)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 70)

        agg = self.results["aggregate_metrics"]

        logger.info(f"\nTotal Queries Evaluated: {agg.get('total_evaluated', 0)}")

        if "frame_retrieval" in agg:
            fr = agg["frame_retrieval"]
            logger.info(f"\nFrame Retrieval:")
            logger.info(f"  F1 Score: {fr['f1_score']['mean']:.3f} (median: {fr['f1_score']['median']:.3f})")
            logger.info(f"  Precision: {fr['precision']['mean']:.3f}")
            logger.info(f"  Recall: {fr['recall']['mean']:.3f}")

        if "answer_quality" in agg:
            aq = agg["answer_quality"]
            logger.info(f"\nAnswer Quality:")
            logger.info(f"  Keyword Recall: {aq['keyword_recall']['mean']:.3f}")
            logger.info(f"  Quality Score: {aq['quality_score']['mean']:.3f}")

        if "system_level" in agg:
            sl = agg["system_level"]
            logger.info(f"\nSystem Level:")
            logger.info(f"  Both Correct: {sl['both_correct']}")
            logger.info(f"  Frames Only: {sl['frames_only_correct']}")
            logger.info(f"  Answer Only: {sl['answer_only_correct']}")
            logger.info(f"  Neither: {sl['neither_correct']}")
            logger.info(f"  End-to-End Accuracy: {sl['end_to_end_accuracy']:.1%}")

        if "by_category" in agg:
            logger.info(f"\nBy Category:")
            for category, stats in agg["by_category"].items():
                logger.info(f"  {category}: {stats['count']} queries, F1={stats['frame_f1_mean']:.3f}")

        logger.info("\n" + "=" * 70)

    def _save_results(self):
        """Save evaluation results to JSON."""
        output_dir = Path(config.DATA_DIR) / "benchmarks" / "evaluation_results"
        output_dir.mkdir(parents=True, exist_ok=True)

        results_file = output_dir / "evaluation_results.json"

        with open(results_file, "w") as f:
            json.dump(self.results, f, indent=2, default=str)

        logger.info(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate system accuracy on benchmark queries")
    parser.add_argument(
        "--queries",
        type=str,
        default=None,
        help="Path to test_queries.json",
    )
    args = parser.parse_args()

    evaluator = BenchmarkEvaluator()
    evaluator.evaluate_all(test_queries_path=args.queries)
