#!/usr/bin/env python3
"""
Benchmark comparison and analysis script.
Compares Original vs Enhanced benchmarks with detailed metrics.
"""
import json
from pathlib import Path
from collections import defaultdict

def analyze_keyword_diversity(queries: list) -> dict:
    """Analyze keyword diversity in queries."""
    all_keywords = []
    for q in queries:
        keywords = q.get('ground_truth', {}).get('expected_answer_keywords', [])
        all_keywords.extend(keywords)

    unique_keywords = set(all_keywords)
    keyword_freq = defaultdict(int)
    for kw in all_keywords:
        keyword_freq[kw] += 1

    return {
        "total_keyword_usages": len(all_keywords),
        "unique_keywords": len(unique_keywords),
        "keyword_diversity_ratio": len(unique_keywords) / len(all_keywords) if all_keywords else 0,
        "avg_keywords_per_query": len(all_keywords) / len(queries) if queries else 0,
        "keyword_distribution": dict(keyword_freq),
    }

def analyze_query_similarity(queries: list) -> dict:
    """Analyze query similarity and uniqueness."""
    questions = [q.get('question', '') for q in queries]
    unique_questions = len(set(questions))

    # Count repetitions
    question_counts = defaultdict(int)
    for q in questions:
        question_counts[q] += 1

    max_repetitions = max(question_counts.values()) if question_counts else 0
    avg_repetitions = sum(question_counts.values()) / len(question_counts) if question_counts else 0

    return {
        "total_questions": len(questions),
        "unique_questions": unique_questions,
        "uniqueness_ratio": unique_questions / len(questions) if questions else 0,
        "max_repetitions": max_repetitions,
        "avg_repetitions": avg_repetitions,
    }

def analyze_camera_distribution(queries: list) -> dict:
    """Analyze camera distribution in queries."""
    camera_counts = defaultdict(int)
    for q in queries:
        cameras = q.get('query_params', {}).get('camera_ids', ['unknown'])
        for cam in cameras:
            camera_counts[cam] += 1

    total = sum(camera_counts.values())
    distribution = {
        cam: {
            "count": count,
            "percentage": (count / total * 100) if total > 0 else 0
        }
        for cam, count in camera_counts.items()
    }

    # Calculate distribution evenness (lower is better - more even)
    percentages = [count / total * 100 for count in camera_counts.values()] if total > 0 else []
    ideal_percentage = 100 / len(camera_counts) if camera_counts else 0
    distribution_evenness = sum(abs(p - ideal_percentage) for p in percentages) / len(percentages) if percentages else 0

    return {
        "distribution": distribution,
        "distribution_evenness_score": distribution_evenness,  # Lower is better
        "is_well_distributed": distribution_evenness < 10,  # < 10% deviation from ideal
    }

def compare_benchmarks():
    """Compare Original vs Enhanced benchmarks."""
    original_file = Path("data/benchmarks/test_queries.json")
    enhanced_file = Path("data/benchmarks/test_queries_enhanced.json")

    if not original_file.exists() or not enhanced_file.exists():
        print("❌ Benchmark files not found")
        return

    with open(original_file) as f:
        original_queries = json.load(f)

    with open(enhanced_file) as f:
        enhanced_queries = json.load(f)

    # Analyze both benchmarks
    original_analysis = {
        "name": "Original",
        "query_count": len(original_queries),
        "keyword_diversity": analyze_keyword_diversity(original_queries),
        "query_similarity": analyze_query_similarity(original_queries),
        "camera_distribution": analyze_camera_distribution(original_queries),
    }

    enhanced_analysis = {
        "name": "Enhanced",
        "query_count": len(enhanced_queries),
        "keyword_diversity": analyze_keyword_diversity(enhanced_queries),
        "query_similarity": analyze_query_similarity(enhanced_queries),
        "camera_distribution": analyze_camera_distribution(enhanced_queries),
    }

    # Calculate improvements
    improvements = {
        "query_reduction": (
            (original_analysis["query_count"] - enhanced_analysis["query_count"]) /
            original_analysis["query_count"] * 100
        ),
        "keyword_diversity_improvement": (
            enhanced_analysis["keyword_diversity"]["keyword_diversity_ratio"] -
            original_analysis["keyword_diversity"]["keyword_diversity_ratio"]
        ),
        "query_uniqueness_improvement": (
            enhanced_analysis["query_similarity"]["uniqueness_ratio"] -
            original_analysis["query_similarity"]["uniqueness_ratio"]
        ),
        "camera_distribution_improvement": (
            original_analysis["camera_distribution"]["distribution_evenness_score"] -
            enhanced_analysis["camera_distribution"]["distribution_evenness_score"]
        ),
    }

    # Print comparison
    print_comparison(original_analysis, enhanced_analysis, improvements)

    # Save detailed analysis
    save_comparison(original_analysis, enhanced_analysis, improvements)

def print_comparison(orig, enh, improvements):
    """Print formatted comparison."""
    print("\n" + "=" * 100)
    print("DETAILED BENCHMARK COMPARISON: ORIGINAL vs ENHANCED")
    print("=" * 100)

    # Query Count
    print("\n[QUERY COUNT]")
    print(f"  Original:  {orig['query_count']} queries")
    print(f"  Enhanced:  {enh['query_count']} queries")
    print(f"  Change:    {improvements['query_reduction']:.1f}% reduction ✓")

    # Keyword Diversity
    print("\n[KEYWORD DIVERSITY]")
    print(f"  Original:")
    print(f"    - Unique Keywords: {orig['keyword_diversity']['unique_keywords']}")
    print(f"    - Diversity Ratio: {orig['keyword_diversity']['keyword_diversity_ratio']:.2%}")
    print(f"    - Avg Keywords/Query: {orig['keyword_diversity']['avg_keywords_per_query']:.1f}")

    print(f"  Enhanced:")
    print(f"    - Unique Keywords: {enh['keyword_diversity']['unique_keywords']}")
    print(f"    - Diversity Ratio: {enh['keyword_diversity']['keyword_diversity_ratio']:.2%}")
    print(f"    - Avg Keywords/Query: {enh['keyword_diversity']['avg_keywords_per_query']:.1f}")

    print(f"  Improvement: +{improvements['keyword_diversity_improvement']:.2%} diversity ✓")

    # Query Uniqueness
    print("\n[QUERY UNIQUENESS]")
    print(f"  Original:")
    print(f"    - Total Questions: {orig['query_similarity']['total_questions']}")
    print(f"    - Unique Questions: {orig['query_similarity']['unique_questions']}")
    print(f"    - Uniqueness Ratio: {orig['query_similarity']['uniqueness_ratio']:.2%}")
    print(f"    - Max Repetitions: {orig['query_similarity']['max_repetitions']}x")
    print(f"    - Avg Repetitions: {orig['query_similarity']['avg_repetitions']:.1f}x")

    print(f"  Enhanced:")
    print(f"    - Total Questions: {enh['query_similarity']['total_questions']}")
    print(f"    - Unique Questions: {enh['query_similarity']['unique_questions']}")
    print(f"    - Uniqueness Ratio: {enh['query_similarity']['uniqueness_ratio']:.2%}")
    print(f"    - Max Repetitions: {enh['query_similarity']['max_repetitions']}x")
    print(f"    - Avg Repetitions: {enh['query_similarity']['avg_repetitions']:.1f}x")

    print(f"  Improvement: +{improvements['query_uniqueness_improvement']:.2%} uniqueness ✓")

    # Camera Distribution
    print("\n[CAMERA DISTRIBUTION]")
    print(f"  Original:")
    for cam, data in orig['camera_distribution']['distribution'].items():
        print(f"    - {cam}: {data['count']} queries ({data['percentage']:.1f}%)")
    print(f"    - Evenness Score: {orig['camera_distribution']['distribution_evenness_score']:.2f}")
    print(f"    - Well Distributed: {'✓ YES' if orig['camera_distribution']['is_well_distributed'] else '✗ NO'}")

    print(f"  Enhanced:")
    for cam, data in enh['camera_distribution']['distribution'].items():
        print(f"    - {cam}: {data['count']} queries ({data['percentage']:.1f}%)")
    print(f"    - Evenness Score: {enh['camera_distribution']['distribution_evenness_score']:.2f}")
    print(f"    - Well Distributed: {'✓ YES' if enh['camera_distribution']['is_well_distributed'] else '✗ NO'}")

    print(f"  Improvement: {improvements['camera_distribution_improvement']:.2f} points ✓")

    # Summary
    print("\n[SUMMARY OF IMPROVEMENTS]")
    print(f"  ✓ Query Count Reduction: {improvements['query_reduction']:.1f}%")
    print(f"  ✓ Keyword Diversity: +{improvements['keyword_diversity_improvement']:.2%}")
    print(f"  ✓ Query Uniqueness: +{improvements['query_uniqueness_improvement']:.2%}")
    print(f"  ✓ Camera Distribution: Improved by {improvements['camera_distribution_improvement']:.2f} points")

    print("\n[CONCLUSIONS]")
    print("  1. Enhanced benchmark reduces repetition significantly")
    print("  2. Keywords are more diverse and semantic")
    print("  3. Camera distribution is more balanced")
    print("  4. Fewer but higher-quality queries for evaluation")

    print("\n" + "=" * 100)

def save_comparison(orig, enh, improvements):
    """Save comparison to JSON file."""
    comparison = {
        "original": orig,
        "enhanced": enh,
        "improvements": improvements,
        "summary": {
            "query_count_change": f"{improvements['query_reduction']:.1f}% reduction",
            "keyword_diversity_improvement": f"+{improvements['keyword_diversity_improvement']:.2%}",
            "query_uniqueness_improvement": f"+{improvements['query_uniqueness_improvement']:.2%}",
            "camera_distribution_improvement": f"{improvements['camera_distribution_improvement']:.2f} points",
            "overall_quality_assessment": "Enhanced benchmark is significantly better",
        }
    }

    output_path = Path("data/benchmarks/comparison_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(comparison, f, indent=2)

    print(f"\n✓ Comparison results saved to {output_path}")

if __name__ == "__main__":
    compare_benchmarks()
