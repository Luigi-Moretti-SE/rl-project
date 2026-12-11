"""Tests for final plot aggregation, summary stats, and headless figure export."""

from pathlib import Path
import tempfile
import unittest

from plot_results import (
    CONFIG_ORDER,
    compute_summary_tables,
    generate_all_plots,
    load_all_results,
    write_summary_markdown,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class PlotResultsTests(unittest.TestCase):
    def test_load_and_aggregate_official_results(self) -> None:
        data = load_all_results(
            dev_dir=REPO_ROOT / "results" / "dev",
            eval_dir=REPO_ROOT / "results" / "eval",
            tune_dir=REPO_ROOT / "runs" / "dqn_tune",
        )
        self.assertEqual(len(data["dev"]), 4)
        self.assertEqual(len(data["eval"]), 4)
        for key in CONFIG_ORDER:
            self.assertEqual(len(data["dev"][key]), 5)
            self.assertEqual(len(data["eval"][key]), 5)

        summary = compute_summary_tables(data)
        dqn_nom = summary["configs"]["dqn_nominal"]["suites"]["held_out_nominal"]["mean_survival_ticks"]
        ppo_var_125 = summary["configs"]["ppo_varied"]["suites"]["speed_1.25x"]["mean_survival_ticks"]
        self.assertAlmostEqual(dqn_nom, 540.1, places=1)
        self.assertAlmostEqual(ppo_var_125, 480.2, places=1)

    def test_generate_all_plots_and_summary_in_temp_dir(self) -> None:
        data = load_all_results(
            dev_dir=REPO_ROOT / "results" / "dev",
            eval_dir=REPO_ROOT / "results" / "eval",
            tune_dir=REPO_ROOT / "runs" / "dqn_tune",
        )
        summary = compute_summary_tables(data)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plot_paths = generate_all_plots(data, summary, tmp_dir / "plots")
            self.assertEqual(len(plot_paths), 10)
            for p in plot_paths:
                self.assertTrue(p.is_file(), f"Missing plot {p}")
                self.assertGreater(p.stat().st_size, 10_000, f"Empty plot {p}")

            md_path = write_summary_markdown(
                summary,
                tmp_dir / "SUMMARY.md",
                plots_dir=tmp_dir / "plots",
                training_dir=tmp_dir / "training_screenshots",
                gameplay_dir=tmp_dir / "gameplay",
            )
            self.assertTrue(md_path.is_file())
            self.assertIn("DQN Nominal", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
