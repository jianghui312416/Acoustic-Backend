import math
import unittest

from backworker.acoustic_model_dispatcher import _ram_native_grid_model
from backworker.bellhop_model.config import load_config as load_bellhop_config
from backworker.bellhop_model.environment import beam_count_for_run
from backworker.ram_model.config import load_config as load_ram_config


class SolverStepConfigTests(unittest.TestCase):
    def test_bellhop_tl_always_uses_automatic_beam_count(self):
        for run_type in ("I", "C", "S"):
            self.assertEqual(beam_count_for_run(run_type, 10), 0)
        self.assertEqual(beam_count_for_run("R", 10), 10)

    def test_bellhop_allows_zero_step_for_solver_automatic_selection(self):
        config = load_bellhop_config(overrides={"STEP_M": 0})
        self.assertEqual(config["STEP_M"], 0)

    def test_bellhop_still_rejects_negative_step(self):
        with self.assertRaisesRegex(ValueError, "STEP_M 不能为负数"):
            load_bellhop_config(overrides={"STEP_M": -1})

    def test_ram_zero_steps_use_frequency_dependent_formulas(self):
        config = load_ram_config(overrides={
            "MODEL": {
                "FREQUENCY_HZ": 300.0,
                "RANGE_STEP_M": 0,
                "DEPTH_STEP_M": 0,
            },
        })
        model = config["MODEL"]
        self.assertIs(model["_RANGE_STEP_AUTO"], True)
        self.assertIs(model["_DEPTH_STEP_AUTO"], True)
        self.assertTrue(math.isclose(model["RANGE_STEP_M"], 8.0 * 1500.0 / 300.0))
        self.assertTrue(math.isclose(model["DEPTH_STEP_M"], 0.1 * 1500.0 / 300.0))

    def test_ram_automatic_limits_follow_each_job_frequency(self):
        config = load_ram_config(overrides={
            "MODEL": {"RANGE_STEP_M": 0, "DEPTH_STEP_M": 0},
        })
        grid = _ram_native_grid_model(
            {"freq_hz": 600.0, "tl_n_range": 100, "tl_n_rd": 100},
            config,
            maximum_range_m=100_000.0,
            output_depth_max_m=1_000.0,
        )
        # 输出对齐可以进一步缩小步长，但不得超过频率公式的上限。
        self.assertGreater(grid["RANGE_STEP_M"], 0.0)
        self.assertLessEqual(grid["RANGE_STEP_M"], 8.0 * 1500.0 / 600.0)
        self.assertGreater(grid["DEPTH_STEP_M"], 0.0)
        self.assertLessEqual(grid["DEPTH_STEP_M"], 0.1 * 1500.0 / 600.0)

    def test_ram_rejects_negative_steps(self):
        with self.assertRaisesRegex(ValueError, "不能为负数"):
            load_ram_config(overrides={"MODEL": {"RANGE_STEP_M": -1}})


if __name__ == "__main__":
    unittest.main()
