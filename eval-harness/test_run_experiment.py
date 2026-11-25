import os
import plistlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parent


class RunExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.sandbox = Path(temporary.name)
        self.harness = self.sandbox / "eval-harness"
        self.harness.mkdir()
        for name in (
            "prepare_output_ufo.py",
            "run_experiment.sh",
            "run_structural_loop.sh",
        ):
            shutil.copy2(HARNESS / name, self.harness / name)

        self.reference = self.sandbox / "original.ufo"
        self.reference.mkdir()
        self.glyphs = self.sandbox / "reference-glyphs"
        self.glyphs.mkdir()
        self.contents = {"A": "A_.glif", "B": "B_.glif"}
        glyph_contents = self.sandbox / "contents.plist"
        glyph_contents.write_bytes(plistlib.dumps(self.contents))
        (self.glyphs / "contents.plist").symlink_to(glyph_contents)
        for filename in self.contents.values():
            (self.glyphs / filename).write_text("reference outline")
        (self.reference / "glyphs").symlink_to(self.glyphs, target_is_directory=True)
        (self.harness / "reference.ufo").symlink_to(
            self.reference, target_is_directory=True
        )

        self.bin_dir = self.sandbox / "bin"
        self.bin_dir.mkdir()
        self.tracer = self.write_executable(
            "img2bez",
            """while [ "$1" != "--name" ]; do shift; done
echo 'Raster IoU 87.3%'
echo 'Overall 0.847'
[ "$2" != "${FAIL_GLYPH:-}" ]
""",
        )
        self.environment = os.environ.copy()
        self.environment.update(
            PATH=f"{self.bin_dir}:{self.environment['PATH']}",
            IMG2BEZ_BIN=str(self.tracer),
            REFERENCE_UFO=str(self.harness / "reference.ufo"),
            GLYPHS_FILTER="A",
        )
        (self.harness / "ensure_venv.sh").write_text("")
        (self.harness / "render_glyph.py").write_text(
            'print("target_height=700\\ny_offset=0")\n'
        )
        (self.harness / "focused_glyphs.txt").write_text("A\n")
        (self.harness / "viz_glyphs.rs").touch()
        self.work = self.harness / "work"

    def write_executable(self, name, script):
        path = self.bin_dir / name
        path.write_text("#!/usr/bin/env bash\n" + script)
        path.chmod(0o755)
        return path

    def run_script(self, script):
        return subprocess.run(
            ["bash", str(self.harness / script)],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_output_copy_preserves_symlinked_reference_and_optional_viz_can_fail(self):
        self.write_executable("designbot", "touch \"$VIZ_ATTEMPT\"\nexit 1\n")
        attempt = self.sandbox / "viz-attempt"
        self.environment["VIZ_ATTEMPT"] = str(attempt)
        result = self.run_script("run_experiment.sh")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(attempt.is_file())
        self.assertIn("glyphs_ok: 1", result.stdout)

        output = self.work / "output.ufo"
        self.assertFalse(output.is_symlink())
        self.assertFalse((output / "glyphs").is_symlink())
        self.assertEqual(list((output / "glyphs").glob("*.glif")), [])
        self.assertEqual(plistlib.loads((output / "glyphs/contents.plist").read_bytes()), {})
        self.assertEqual(
            plistlib.loads((self.glyphs / "contents.plist").read_bytes()), self.contents
        )
        for filename in self.contents.values():
            self.assertEqual(
                (self.glyphs / filename).read_text(), "reference outline"
            )

    def test_metrics_from_failed_trace_do_not_count(self):
        self.environment.update(GLYPHS_FILTER="A B", FAIL_GLYPH="B")
        result = self.run_script("run_experiment.sh")
        self.assertEqual(result.returncode, 1)
        self.assertIn("glyphs_ok: 1", result.stdout)
        self.assertIn("glyphs_failed: 1", result.stdout)
        self.assertIn("FAIL B (trace error", result.stdout)

    def test_structural_loop_rejects_stale_output_when_experiment_fails_early(self):
        (self.work / "output.ufo").mkdir(parents=True)
        self.tracer.unlink()
        (self.harness / "structural_report.py").write_text(
            'print("unexpected structural report")\n'
        )
        result = self.run_script("run_structural_loop.sh")
        self.assertEqual(result.returncode, 1)
        self.assertIn("not executable", result.stdout)
        self.assertNotIn("unexpected structural report", result.stdout)


if __name__ == "__main__":
    unittest.main()
