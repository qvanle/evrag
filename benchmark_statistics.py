#!/usr/bin/env python3
"""
Comprehensive benchmark statistics and analysis script.
Evaluates all benchmarks and generates statistics for reporting.
"""
import json
import sys
from pathlib import Path
from collections import defaultdict
import statistics as stats

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.core import config
from src.services import VectorDBService


class BenchmarkStatistics:
    """Collect and analyze benchmark statistics."""

    def __init__(self):
        self.db = VectorDBService()
        self.results = {}

    def analyze_queries(self, queries_file: str, benchmark_name: str):
        """Analyze a benchmark query file."""
        path = Path(queries_file)
        if not path.exists():
            print(f"⚠ {benchmark_name}: {queries_file} not found")
            return None

        with open(path) as f:
            queries = json.load(f)

        stats_dict = {
            "name": benchmark_name,
            "file": str(path),
            "total_queries": len(queries),
            "by_category": defaultdict(int),
            "by_camera": defaultdict(int),
            "by_difficulty": defaultdict(int),
            "keyword_stats": defaultdict(int),
            "sample_queries": []
        }

        # Analyze queries
        for query in queries:
            # Category
            category = query.get('category', 'unknown')
            stats_dict['by_category'][category] += 1

            # Camera
            cameras = query.get('query_params', {}).get('camera_ids', ['unknown'])
            for cam in cameras:
                stats_dict['by_camera'][cam] += 1

            # Difficulty
            difficulty = query.get('difficulty', 'unknown')
            stats_dict['by_difficulty'][difficulty] += 1

            # Keywords
            keywords = query.get('ground_truth', {}).get('expected_answer_keywords', [])
            for kw in keywords:
                stats_dict['keyword_stats'][kw] += 1

        # Convert defaultdicts to regular dicts
        stats_dict['by_category'] = dict(stats_dict['by_category'])
        stats_dict['by_camera'] = dict(stats_dict['by_camera'])
        stats_dict['by_difficulty'] = dict(stats_dict['by_difficulty'])
        stats_dict['keyword_stats'] = dict(stats_dict['keyword_stats'])

        # Sample queries
        for q in queries[:3]:
            stats_dict['sample_queries'].append({
                "id": q.get('id'),
                "question": q.get('question', q.get('question', ''))[:100],
                "category": q.get('category'),
                "difficulty": q.get('difficulty')
            })

        return stats_dict

    def analyze_database(self):
        """Analyze database statistics."""
        # Load from existing stats if available
        stats_file = Path(config.DATA_DIR) / "benchmarks" / "database_stats.json"
        if stats_file.exists():
            with open(stats_file) as f:
                db_stats = json.load(f)
            return db_stats

        print("⚠ database_stats.json not found, using ChromaDB directly")
        all_data = self.db._collection.get(include=["metadatas"])

        frames_by_camera = defaultdict(list)
        for metadata in all_data['metadatas']:
            camera = metadata.get('camera_id', 'unknown')
            frames_by_camera[camera].append(metadata)

        db_stats = {
            "total_frames": len(all_data['ids']),
            "cameras": {cam: len(frames) for cam, frames in frames_by_camera.items()},
            "frames_per_camera": {cam: len(frames) for cam, frames in frames_by_camera.items()}
        }

        return db_stats

    def generate_report(self):
        """Generate comprehensive statistics report."""
        report = {
            "timestamp": str(Path.cwd()),
            "database": self.analyze_database(),
            "benchmarks": {}
        }

        # Analyze each benchmark
        benchmark_files = [
            ("data/benchmarks/test_queries.json", "Original Benchmark"),
            ("data/benchmarks/test_queries_enhanced.json", "Enhanced Benchmark"),
            ("data/benchmarks/test_queries_blip.json", "BLIP-based Benchmark"),
        ]

        for file_path, name in benchmark_files:
            stats = self.analyze_queries(file_path, name)
            if stats:
                report["benchmarks"][name] = stats

        self.results = report
        return report

    def print_summary(self):
        """Print human-readable summary."""
        print("\n" + "=" * 80)
        print("BENCHMARK STATISTICS SUMMARY")
        print("=" * 80)

        # Database
        print("\n[DATABASE OVERVIEW]")
        db = self.results['database']
        print(f"  Total Frames: {db.get('total_frames', 'N/A')}")
        print(f"  Cameras: {db.get('cameras', {})}")

        # Benchmarks
        for name, stats in self.results['benchmarks'].items():
            print(f"\n[{name.upper()}]")
            print(f"  Total Queries: {stats['total_queries']}")

            if stats['by_camera']:
                print(f"  By Camera: {stats['by_camera']}")

            if stats['by_category']:
                print(f"  By Category: {stats['by_category']}")

            if stats['by_difficulty']:
                print(f"  By Difficulty: {stats['by_difficulty']}")

            # Top keywords
            if stats['keyword_stats']:
                top_kw = sorted(stats['keyword_stats'].items(), key=lambda x: x[1], reverse=True)[:5]
                print(f"  Top Keywords: {dict(top_kw)}")

            # Sample
            if stats['sample_queries']:
                print(f"  Sample Query: {stats['sample_queries'][0]['question']}...")

        print("\n" + "=" * 80)

    def save_statistics(self, output_file: str = "data/benchmarks/statistics.json"):
        """Save statistics to JSON file."""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"✓ Statistics saved to {output_file}")
        return output_file


def generate_markdown_table(name: str, stats: dict) -> str:
    """Generate markdown table for benchmark statistics."""
    markdown = f"\n### {name}\n\n"

    markdown += f"**Total Queries**: {stats['total_queries']}\n\n"

    # By Camera
    if stats['by_camera']:
        markdown += "**Queries by Camera**:\n"
        markdown += "| Camera | Count | % |\n"
        markdown += "|--------|-------|---|\n"
        total = sum(stats['by_camera'].values())
        for cam in sorted(stats['by_camera'].keys()):
            count = stats['by_camera'][cam]
            pct = (count / total * 100) if total > 0 else 0
            markdown += f"| {cam} | {count} | {pct:.1f}% |\n"

    # By Category
    if stats['by_category']:
        markdown += "\n**Queries by Category**:\n"
        markdown += "| Category | Count |\n"
        markdown += "|----------|-------|\n"
        for cat in sorted(stats['by_category'].keys()):
            markdown += f"| {cat} | {stats['by_category'][cat]} |\n"

    # Top Keywords
    if stats['keyword_stats']:
        top_kw = sorted(stats['keyword_stats'].items(), key=lambda x: x[1], reverse=True)[:10]
        markdown += "\n**Top Keywords** (most frequent):\n"
        markdown += "| Keyword | Frequency |\n"
        markdown += "|---------|----------|\n"
        for kw, freq in top_kw:
            markdown += f"| {kw} | {freq} |\n"

    return markdown


def update_report_with_statistics(stats: BenchmarkStatistics):
    """Update REPORT.md with actual benchmark statistics."""
    report_path = Path("REPORT.md")

    if not report_path.exists():
        print("⚠ REPORT.md not found")
        return

    # Read current report
    with open(report_path) as f:
        content = f.read()

    # Find the section to replace
    if "## Part 11: Benchmark Statistics" not in content:
        # Add new section before conclusion
        new_section = "\n---\n\n## Part 11: Benchmark Statistics\n\n"
        new_section += "### Dataset Statistics\n\n"

        # Add database stats
        db = stats.results['database']
        new_section += f"**Total Frames**: {db.get('total_frames', 'N/A')}\n\n"
        if db.get('cameras'):
            new_section += "**Frames by Camera**:\n"
            new_section += "| Camera | Frames |\n"
            new_section += "|--------|--------|\n"
            for cam in sorted(db.get('cameras', {}).keys()):
                new_section += f"| {cam} | {db['cameras'][cam]} |\n"

        # Add benchmark stats
        for name, bench_stats in stats.results['benchmarks'].items():
            new_section += generate_markdown_table(name, bench_stats)

        # Insert before conclusion
        conclusion_idx = content.find("## Conclusion")
        if conclusion_idx > 0:
            content = content[:conclusion_idx] + new_section + "\n" + content[conclusion_idx:]
        else:
            content += new_section

        # Write updated report
        with open(report_path, 'w') as f:
            f.write(content)

        print(f"✓ Updated REPORT.md with benchmark statistics")
        return True

    return False


if __name__ == "__main__":
    print("Analyzing benchmark statistics...")

    # Generate statistics
    bench_stats = BenchmarkStatistics()
    bench_stats.generate_report()
    bench_stats.print_summary()

    # Save statistics
    bench_stats.save_statistics()

    # Update report
    update_report_with_statistics(bench_stats)

    print("\n✓ Benchmark statistics analysis complete!")
