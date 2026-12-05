from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("opencv-python-headless/numpy not installed in active Python") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_old_photo.workflow import (
    CAPYBARA_FONT_NAME,
    DOCALIGNER_MODEL_NAME,
    EXTRACT_CLEANUP_PROFILES,
    InnerContentRectDetectionError,
    MAX_VALID_INNER_CONTENT_MARGIN_RATIO,
    MIN_VALID_INNER_CONTENT_AREA_RATIO,
    SUPPORTED_INPUT_IMAGE_SUFFIXES,
    _pick_side_coordinate_from_projection,
    RestorePaths,
    build_batch_item_relative_dir,
    build_batch_export_stage_names,
    build_border_band_mask,
    build_capybara_font_target,
    build_bootstrap_commands,
    build_codeformer_command,
    build_codeformer_basicsr_version_file,
    build_colorize_command,
    build_ddcolor_model_dir,
    build_extract_bootstrap_commands,
    build_extract_command,
    build_full_frame_quad,
    build_huggingface_model_cache_dir,
    build_paths,
    default_workspace_dir,
    build_weight_downloads,
    canonical_ddcolor_repo_id,
    collect_input_images,
    compute_rectified_size,
    copy_batch_stage_output,
    crop_image_to_inner_content_quad,
    detect_inner_content_quad,
    find_existing_font_source,
    imread_color_upright,
    is_plausible_inner_content_quad,
    is_supported_input_image,
    order_quad_points,
    render_codeformer_basicsr_version,
)
from agent_old_photo.pipeline import build_manifest_columns, build_pipeline_dir_name


@unittest.skipIf(cv2 is None or np is None, "opencv-python-headless/numpy not installed in active Python")
class WorkflowTests(unittest.TestCase):
    def build_synthetic_rectified_photo(
        self, height: int = 320, width: int = 420, border: tuple[int, int, int, int] = (34, 26, 39, 31)
    ) -> tuple[np.ndarray, np.ndarray]:
        top, right, bottom, left = border
        image = np.full((height, width, 3), (238, 240, 246), dtype=np.uint8)
        expected_quad = np.array(
            [
                [float(left), float(top)],
                [float(width - right - 1), float(top)],
                [float(width - right - 1), float(height - bottom - 1)],
                [float(left), float(height - bottom - 1)],
            ],
            dtype=np.float32,
        )

        content = np.full((height - top - bottom, width - left - right, 3), (176, 172, 160), dtype=np.uint8)
        y_coords = np.linspace(0.0, 1.0, content.shape[0], dtype=np.float32)[:, None]
        x_coords = np.linspace(0.0, 1.0, content.shape[1], dtype=np.float32)[None, :]
        content[:, :, 0] = np.clip(140 + 60 * y_coords + 20 * x_coords, 0, 255).astype(np.uint8)
        content[:, :, 1] = np.clip(132 + 50 * y_coords, 0, 255).astype(np.uint8)
        content[:, :, 2] = np.clip(120 + 40 * x_coords, 0, 255).astype(np.uint8)
        cv2.circle(content, (content.shape[1] // 3, content.shape[0] // 2), 42, (70, 72, 76), -1)
        cv2.rectangle(content, (content.shape[1] // 2, 26), (content.shape[1] - 48, content.shape[0] - 34), (95, 98, 104), 3)
        cv2.line(content, (0, content.shape[0] - 26), (content.shape[1] - 1, content.shape[0] - 10), (62, 64, 68), 5)
        image[top : height - bottom, left : width - right] = content
        image = cv2.GaussianBlur(image, (5, 5), 0)
        return image, expected_quad

    def build_synthetic_portrait_with_internal_background_edges(
        self, height: int = 520, width: int = 380
    ) -> tuple[np.ndarray, np.ndarray]:
        image = np.full((height, width, 3), 245, dtype=np.uint8)
        top, right, bottom, left = 40, 38, 46, 34
        expected_quad = np.array(
            [
                [float(left), float(top)],
                [float(width - right - 1), float(top)],
                [float(width - right - 1), float(height - bottom - 1)],
                [float(left), float(height - bottom - 1)],
            ],
            dtype=np.float32,
        )

        image[top : height - bottom, left : width - right] = (205, 205, 205)
        cv2.rectangle(image, (left, top), (width - right - 1, height - bottom - 1), (172, 172, 172), 2)
        image = cv2.GaussianBlur(image, (5, 5), 0)

        inner_top, inner_right, inner_bottom, inner_left = 78, 92, 82, 88
        cv2.rectangle(
            image,
            (inner_left, inner_top),
            (width - inner_right - 1, height - inner_bottom - 1),
            (226, 226, 226),
            -1,
        )
        cv2.rectangle(
            image,
            (inner_left, inner_top),
            (width - inner_right - 1, height - inner_bottom - 1),
            (148, 148, 148),
            3,
        )

        center_x = (inner_left + width - inner_right - 1) // 2
        center_y = (inner_top + height - inner_bottom - 1) // 2 - 30
        cv2.circle(image, (center_x, center_y), 62, (60, 60, 60), -1)
        cv2.ellipse(image, (center_x, center_y + 120), (95, 130), 0, 0, 180, (80, 80, 80), -1)
        cv2.rectangle(image, (left, top), (width - right - 1, height - bottom - 1), (176, 176, 176), 1)
        return image, expected_quad

    def test_build_paths_uses_workspace_home_when_configured(self):
        repo_root = Path("/tmp/agent-old-photo-workflow").resolve()
        workspace_root = Path("/tmp/old-photo-runtime").resolve()
        paths = build_paths(repo_root=repo_root, workspace_root=workspace_root)
        self.assertEqual(paths.repo_root, repo_root)
        self.assertEqual(paths.base_dir, repo_root)
        self.assertEqual(paths.workspace_dir, workspace_root)
        self.assertEqual(paths.input_dir, workspace_root / "input")
        self.assertEqual(paths.output_dir, workspace_root / "output")
        self.assertEqual(paths.venv_dir, repo_root / ".venv")
        self.assertEqual(paths.extract_venv_dir, repo_root / ".venv-extract")
        self.assertEqual(paths.codeformer_dir, workspace_root / "repos" / "CodeFormer")
        self.assertEqual(paths.ddcolor_dir, workspace_root / "repos" / "DDColor")
        self.assertEqual(paths.docaligner_cache, workspace_root / "models" / "docaligner" / DOCALIGNER_MODEL_NAME)

    def test_build_paths_defaults_workspace_to_user_data_dir(self):
        repo_root = Path("/tmp/agent-old-photo-workflow").resolve()
        paths = build_paths(repo_root=repo_root)
        self.assertEqual(paths.workspace_dir, default_workspace_dir())

    def test_bootstrap_commands_include_repo_clones_and_runtime_packages(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        commands = build_bootstrap_commands(paths, python_executable="/opt/homebrew/bin/python3.10")
        self.assertEqual(commands[0], ["/opt/homebrew/bin/python3.10", "-m", "venv", str(paths.venv_dir)])
        self.assertIn([str(paths.venv_python), "-m", "pip", "install", "numpy<2", "torch==2.1.2", "torchvision==0.16.2"], commands)
        self.assertTrue(any("timm" in command for command in commands))
        self.assertTrue(any("huggingface-hub" in command for command in commands))
        self.assertIn(
            ["git", "clone", "--depth=1", "https://github.com/piddnad/DDColor.git", str(paths.ddcolor_dir)],
            commands,
        )

    def test_extract_bootstrap_commands_use_isolated_runtime(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        commands = build_extract_bootstrap_commands(paths, python_executable="/opt/homebrew/bin/python3.10")
        self.assertEqual(commands[0], ["/opt/homebrew/bin/python3.10", "-m", "venv", str(paths.extract_venv_dir)])
        install_command = commands[-1]
        self.assertIn("docaligner-docsaid==1.1.1", install_command)
        self.assertIn("onnxruntime==1.22.0", install_command)
        self.assertIn("opencv-python==4.13.0.92", install_command)
        self.assertIn("gdown", install_command)

    def test_codeformer_command_targets_root_level_runner(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        command = build_codeformer_command(
            paths,
            input_path=Path("/tmp/agent-old-photo-workflow/input/example.png"),
            output_path=Path("/tmp/agent-old-photo-workflow/output/run"),
            fidelity=0.7,
        )
        self.assertEqual(command[0], str(paths.venv_python))
        self.assertTrue(command[1].endswith("restore_runner.py"))
        self.assertIn("--model", command)
        self.assertIn("codeformer", command)

    def test_colorize_command_targets_runner_and_model_name(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        command = build_colorize_command(
            paths,
            input_path=Path("/tmp/agent-old-photo-workflow/output/restore/final.png"),
            output_path=Path("/tmp/agent-old-photo-workflow/output/colorized/final_color.png"),
            model_name="ddcolor_modelscope",
        )
        self.assertEqual(command[0], str(paths.venv_python))
        self.assertTrue(command[1].endswith("colorize_runner.py"))
        self.assertIn("--model-name", command)
        self.assertIn("ddcolor_modelscope", command)

    def test_ddcolor_repo_id_and_local_model_dir_are_stable(self):
        self.assertEqual(canonical_ddcolor_repo_id("ddcolor_modelscope"), "piddnad/ddcolor_modelscope")
        self.assertEqual(canonical_ddcolor_repo_id("piddnad/ddcolor_paper_tiny"), "piddnad/ddcolor_paper_tiny")
        self.assertEqual(
            build_ddcolor_model_dir(Path("/tmp/agent-old-photo-workflow"), "piddnad/ddcolor_paper_tiny"),
            Path("/tmp/agent-old-photo-workflow/models/ddcolor/ddcolor_paper_tiny"),
        )
        self.assertEqual(
            build_huggingface_model_cache_dir(
                "piddnad/ddcolor_modelscope", cache_root=Path("/tmp/hf-cache")
            ),
            Path("/tmp/hf-cache/models--piddnad--ddcolor_modelscope"),
        )

    def test_extract_command_targets_root_level_extract_script(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        command = build_extract_command(
            paths,
            input_path=Path("/tmp/agent-old-photo-workflow/input/example.jpg"),
            output_dir=Path("/tmp/agent-old-photo-workflow/output/extract"),
        )
        self.assertEqual(command[0], str(paths.extract_venv_python))
        self.assertTrue(command[1].endswith("extract_photo.py"))
        self.assertIn("--cleanup-profile", command)
        self.assertEqual(command[-1], "conservative")

    def test_weight_downloads_include_codeformer_and_facelib_assets(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        downloads = build_weight_downloads(paths)
        self.assertIn(
            (
                "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
                paths.codeformer_dir / "weights" / "CodeFormer" / "codeformer.pth",
            ),
            downloads,
        )

    def test_order_quad_points_returns_tl_tr_br_bl(self):
        unordered = np.array([[741.0, 894.0], [73.0, 195.0], [12.0, 896.0], [719.0, 202.0]], dtype=np.float32)
        ordered = order_quad_points(unordered)
        expected = np.array([[73.0, 195.0], [719.0, 202.0], [741.0, 894.0], [12.0, 896.0]], dtype=np.float32)
        self.assertTrue(np.allclose(ordered, expected))

    def test_compute_rectified_size_uses_longest_edges(self):
        points = np.array([[73.0, 195.0], [719.0, 202.0], [741.0, 894.0], [12.0, 896.0]], dtype=np.float32)
        width, height = compute_rectified_size(points)
        self.assertEqual((width, height), (729, 704))

    def test_build_border_band_mask_keeps_only_outer_frame(self):
        mask = build_border_band_mask(height=6, width=8, thickness=1)
        expected = np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 0, 0, 1],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.uint8,
        )
        self.assertTrue(np.array_equal(mask, expected))

    def test_cleanup_profiles_include_conservative_and_strong(self):
        self.assertEqual(EXTRACT_CLEANUP_PROFILES, ("conservative", "strong"))

    def test_supported_input_suffixes_cover_common_photo_formats(self):
        self.assertIn(".jpeg", SUPPORTED_INPUT_IMAGE_SUFFIXES)
        self.assertIn(".png", SUPPORTED_INPUT_IMAGE_SUFFIXES)
        self.assertTrue(is_supported_input_image(Path("family_photo.JPEG")))
        self.assertFalse(is_supported_input_image(Path("notes.txt")))

    def test_collect_input_images_from_directory_is_recursive_and_sorted(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "b").mkdir()
            (root / "a").mkdir()
            (root / "a" / "001.png").write_bytes(b"png")
            (root / "b" / "002.jpeg").write_bytes(b"jpg")
            (root / "b" / "ignored.txt").write_text("x", encoding="utf-8")
            images = collect_input_images(root)
            self.assertEqual(
                images,
                [root / "a" / "001.png", root / "b" / "002.jpeg"],
            )

    def test_collect_input_images_rejects_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                collect_input_images(Path(tmp_dir))

    def test_build_batch_item_relative_dir_preserves_relative_tree_and_extension(self):
        input_root = Path("/tmp/agent-old-photo-workflow/input")
        image_path = input_root / "album" / "scan 01.jpeg"
        relative_dir = build_batch_item_relative_dir(input_root, image_path)
        self.assertEqual(relative_dir, Path("album/scan 01__jpeg"))

    def test_build_batch_export_stage_names_defaults_to_most_human_friendly_outputs(self):
        self.assertEqual(build_batch_export_stage_names("extract_restore"), ("final_restore",))
        self.assertEqual(build_batch_export_stage_names("extract_restore_colorize"), ("final_colorized",))

    def test_build_batch_export_stage_names_can_include_intermediate_exports(self):
        self.assertEqual(
            build_batch_export_stage_names("extract_restore", include_intermediate_exports=True),
            ("final_extract", "final_restore"),
        )
        self.assertEqual(
            build_batch_export_stage_names("extract_restore_colorize", include_intermediate_exports=True),
            ("final_extract", "final_restore", "final_colorized"),
        )

    def test_build_pipeline_dir_name_formats_single_and_batch_variants(self):
        self.assertEqual(
            build_pipeline_dir_name("restore", "codeformer", "20260403_230000", is_batch=False),
            "20260403_230000_restore_codeformer",
        )
        self.assertEqual(
            build_pipeline_dir_name("extract_restore_colorize", "codeformer", "20260403_230000", is_batch=True),
            "20260403_230000_batch_extract_restore_colorize_codeformer",
        )

    def test_build_manifest_columns_follow_pipeline_kind(self):
        self.assertEqual(
            build_manifest_columns("extract_restore"),
            ("input_path", "item_dir", "extract_image", "restore_image"),
        )
        self.assertEqual(
            build_manifest_columns("extract_restore_colorize"),
            ("input_path", "item_dir", "extract_image", "restore_image", "colorized_image"),
        )

    def test_copy_batch_stage_output_materializes_real_file_and_replaces_symlink(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "items" / "sample.png"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"final-image")

            stage_root = root / "final_colorized"
            stage_root.mkdir(parents=True, exist_ok=True)
            destination = stage_root / "album" / "sample__jpeg.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(source)

            copied = copy_batch_stage_output(source, stage_root, Path("album/sample__jpeg"))
            self.assertEqual(copied, destination)
            self.assertTrue(copied.exists())
            self.assertFalse(copied.is_symlink())
            self.assertEqual(copied.read_bytes(), b"final-image")

    def test_copy_batch_stage_output_reencodes_decodable_image_as_png(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "items" / "sample.jpg"
            source.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(source), np.full((8, 10, 3), (20, 80, 160), dtype=np.uint8))

            copied = copy_batch_stage_output(source, root / "final", Path("album/sample__jpg"))

            self.assertEqual(copied.suffix, ".png")
            decoded = cv2.imread(str(copied), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertTrue(np.allclose(decoded, cv2.imread(str(source), cv2.IMREAD_COLOR)))

    def test_imread_color_upright_applies_exif_orientation(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "rotated.jpg"
            image = Image.new("RGB", (12, 6), (255, 0, 0))
            exif = image.getexif()
            exif[274] = 6
            image.save(source, exif=exif)

            decoded = imread_color_upright(source)

            self.assertEqual(decoded.shape[:2], (12, 6))
            self.assertTrue(np.all(decoded[:, :, 2] > 240))

    def test_pick_side_coordinate_from_projection_detects_paper_to_content_transition(self):
        paper_score = np.full((80, 120), 0.7, dtype=np.float32)
        paper_score[:, :16] = 0.05
        paper_score[:, 101:] = 0.05
        left, _ = _pick_side_coordinate_from_projection(paper_score, "left", 4, 54)
        right, _ = _pick_side_coordinate_from_projection(paper_score, "right", 66, 116)
        self.assertGreaterEqual(left, 13)
        self.assertLessEqual(left, 18)
        self.assertGreaterEqual(right, 98)
        self.assertLessEqual(right, 103)

    def test_is_plausible_inner_content_quad_accepts_reasonable_inset(self):
        quad = np.array([[455.0, 357.0], [1717.0, 357.0], [1717.0, 2290.0], [455.0, 2290.0]], dtype=np.float32)
        self.assertTrue(is_plausible_inner_content_quad((2562, 1816, 3), quad))

    def test_is_plausible_inner_content_quad_rejects_overcropped_candidate(self):
        quad = np.array([[147.0, 120.0], [887.0, 120.0], [887.0, 1445.0], [147.0, 1445.0]], dtype=np.float32)
        self.assertFalse(is_plausible_inner_content_quad((2404, 1403, 3), quad))

    def test_build_full_frame_quad_matches_image_corners(self):
        quad = build_full_frame_quad(420, 320)
        expected = np.array([[0.0, 0.0], [419.0, 0.0], [419.0, 319.0], [0.0, 319.0]], dtype=np.float32)
        self.assertTrue(np.array_equal(quad, expected))

    def test_detect_inner_content_quad_finds_rectangular_content(self):
        rectified, expected_quad = self.build_synthetic_rectified_photo()
        quad = detect_inner_content_quad(rectified)
        self.assertTrue(np.allclose(quad, expected_quad, atol=3.0))

        cropped = crop_image_to_inner_content_quad(rectified, quad)
        self.assertLessEqual(abs(cropped.shape[0] - (320 - 34 - 39)), 1)
        self.assertLessEqual(abs(cropped.shape[1] - (420 - 26 - 31)), 2)
        border_mean = float(
            np.concatenate(
                [
                    cropped[0, :, :].reshape(-1, 3),
                    cropped[-1, :, :].reshape(-1, 3),
                    cropped[:, 0, :].reshape(-1, 3),
                    cropped[:, -1, :].reshape(-1, 3),
                ],
                axis=0,
            ).mean()
        )
        self.assertLess(border_mean, 215.0)

    def test_detect_inner_content_quad_prefers_outer_content_boundary_over_internal_portrait_edges(self):
        rectified, expected_quad = self.build_synthetic_portrait_with_internal_background_edges()
        quad = detect_inner_content_quad(rectified)
        self.assertTrue(np.allclose(quad, expected_quad, atol=12.0))

    def test_detect_inner_content_quad_raises_without_valid_content_rectangle(self):
        rectified = np.full((260, 360, 3), 244, dtype=np.uint8)
        with self.assertRaises(InnerContentRectDetectionError):
            detect_inner_content_quad(rectified)

    def test_build_capybara_font_target_points_into_extract_site_packages(self):
        target = build_capybara_font_target(Path("/tmp/agent-old-photo-workflow/.venv-extract"), 3, 10)
        expected = (
            Path("/tmp/agent-old-photo-workflow/.venv-extract")
            / "lib/python3.10/site-packages/capybara/vision/visualization"
            / CAPYBARA_FONT_NAME
        )
        self.assertEqual(target, expected)

    def test_find_existing_font_source_returns_first_available_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            existing_font = Path(temp_dir) / "available.ttf"
            later_font = Path(temp_dir) / "later.ttf"
            existing_font.touch()
            later_font.touch()
            candidates = (
                Path(temp_dir) / "missing.ttf",
                existing_font,
                later_font,
            )
            self.assertEqual(find_existing_font_source(candidates), existing_font)

    def test_build_codeformer_basicsr_version_file_points_to_local_repo_asset(self):
        target = build_codeformer_basicsr_version_file(Path("/tmp/agent-old-photo-workflow/repos/CodeFormer"))
        self.assertEqual(target, Path("/tmp/agent-old-photo-workflow/repos/CodeFormer/basicsr/version.py"))

    def test_render_codeformer_basicsr_version_matches_upstream_shape(self):
        rendered = render_codeformer_basicsr_version("1.3.2", "abcdef0", "Fri Apr  3 18:10:00 2026")
        self.assertIn("__version__ = '1.3.2'", rendered)
        self.assertIn("__gitsha__ = 'abcdef0'", rendered)
        self.assertIn("version_info = (1, 3, 2)", rendered)

    def test_paths_dataclass_type(self):
        paths = build_paths(Path("/tmp/agent-old-photo-workflow"))
        self.assertIsInstance(paths, RestorePaths)




@unittest.skipIf(cv2 is None or np is None, "opencv-python-headless/numpy not installed in active Python")
class PipelineReadbackTests(unittest.TestCase):
    def make_image(self, root, name="original.png"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((24, 32, 3), 120, dtype=np.uint8))
        return path

    @staticmethod
    def stage(paths, source, destination, options):
        output = destination / "final.png"
        cv2.imwrite(str(output), cv2.imread(str(source)))
        return output

    def test_success_result_and_readonly_review_bind_stage_bytes(self):
        from unittest.mock import patch
        from agent_old_photo.pipeline import PipelineOptions, run_extract_restore_colorize_pipeline
        from agent_old_photo.results import read_result, review_result, file_digest
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = self.make_image(root)
            with patch("agent_old_photo.pipeline.run_extract_stage", self.stage), patch("agent_old_photo.pipeline.run_restore_stage", self.stage), patch("agent_old_photo.pipeline.run_colorize_stage", self.stage):
                result = run_extract_restore_colorize_pipeline(PipelineOptions(source, root / "output"))
            value = read_result(result.pipeline_dir)
            self.assertEqual((value["status"], value["item_count"], value["input_count"]), ("success", 1, 1))
            self.assertEqual([a["stage"] for a in value["items"][0]["artifacts"]], ["original", "extracted", "restored", "colorized"])
            result_hash = file_digest(result.pipeline_dir / "result.json")
            review = review_result(value, root)
            self.assertTrue(all(a["freshness"] == "current" for a in review["items"][0]["artifacts"]))
            self.assertEqual(file_digest(result.pipeline_dir / "result.json"), result_hash)
            source.write_bytes(b"changed")
            self.assertEqual(review_result(value, root)["items"][0]["artifacts"][0]["freshness"], "changed")
            with self.assertRaisesRegex(ValueError, "revision changed"):
                read_result(result.pipeline_dir, "sha256:stale")

    def test_batch_failure_retains_completed_manifest_and_partial_stage(self):
        import csv
        from unittest.mock import patch
        from agent_old_photo.pipeline import PipelineOptions, PipelineExecutionError, run_extract_restore_pipeline
        from agent_old_photo.results import read_result, file_digest
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.make_image(root / "input", "a.png")
            self.make_image(root / "input", "b.png")
            calls = 0
            def restore(paths, source, destination, options):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("synthetic model failure")
                return self.stage(paths, source, destination, options)
            with patch("agent_old_photo.pipeline.run_extract_stage", self.stage), patch("agent_old_photo.pipeline.run_restore_stage", restore):
                with self.assertRaises(PipelineExecutionError) as raised:
                    run_extract_restore_pipeline(PipelineOptions(root / "input", root / "output"))
            value = read_result(raised.exception.result.pipeline_dir)
            self.assertEqual((value["status"], value["item_count"], value["input_count"]), ("partial", 1, 2))
            self.assertEqual([item["status"] for item in value["items"]], ["success", "failed"])
            with open(value["manifest_path"], newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["input_path"], value["items"][0]["artifacts"][0]["artifact_ref"])
            self.assertEqual(file_digest(Path(value["manifest_path"])), value["manifest_revision"])
            self.assertEqual(value["error"]["message"], "synthetic model failure")

    def test_failed_and_unknown_results_do_not_claim_completion_or_retry(self):
        from unittest.mock import patch
        from agent_old_photo.pipeline import PipelineOptions, PipelineExecutionError, run_restore_pipeline
        from agent_old_photo.results import read_result
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = self.make_image(root)
            for failure, status in [(RuntimeError("no model"), "failed"), (KeyboardInterrupt(), "unknown")]:
                with patch("agent_old_photo.pipeline.run_restore_stage", side_effect=failure) as runner:
                    with self.assertRaises(PipelineExecutionError) as raised:
                        run_restore_pipeline(PipelineOptions(source, root / "output", timestamp=status))
                    self.assertEqual(runner.call_count, 1)
                value = read_result(raised.exception.result.pipeline_dir)
                self.assertEqual((value["status"], value["item_count"]), (status, 0))
                with self.assertRaises(FileExistsError):
                    run_restore_pipeline(PipelineOptions(source, root / "output", timestamp=status))

    def test_cli_json_and_subprocess_logs_use_separate_streams(self):
        import json
        import subprocess
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = self.make_image(root)
            # A real subprocess backend exercises stdout routing without downloading models.
            harness = '''import sys
from unittest.mock import patch
from agent_old_photo.cli import main
code = "import pathlib,shutil,sys; d=pathlib.Path(sys.argv[2]); d.mkdir(exist_ok=True); shutil.copyfile(sys.argv[1],d/'final.png'); print('model progress')"
def command(paths, **kwargs):
    return [sys.executable, '-c', code, str(kwargs['input_path']), str(kwargs['output_path'])]
with patch('agent_old_photo.pipeline.build_restore_command', command):
    raise SystemExit(main(sys.argv[1:]))
'''
            completed = subprocess.run([sys.executable, "-c", harness, "restore", str(source), str(root / "output"), "--json"], text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            value = json.loads(completed.stdout)
            self.assertEqual(value["status"], "success")
            self.assertIn("model progress", completed.stderr)
            readback = subprocess.run([sys.executable, "-m", "agent_old_photo.cli", "inspect", value["result_path"], "--json"], text=True, capture_output=True, check=False)
            self.assertEqual(json.loads(readback.stdout), value)

    def test_contribution_uses_same_result_and_enforces_workspace(self):
        import json
        import os
        import subprocess
        from unittest.mock import patch
        from agent_old_photo.pipeline import PipelineOptions, run_restore_pipeline
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = self.make_image(root)
            with patch("agent_old_photo.pipeline.run_restore_stage", self.stage):
                result = run_restore_pipeline(PipelineOptions(source, root / "output"))
            request = {"schema_version": "opl-package-app-contribution-request.v1", "operation": "read", "ref": "old-photo.v1#review", "input": {"result_path": str(result.pipeline_dir)}}
            env = {**os.environ, "OPL_PROFILE_WORKSPACE": str(root)}
            command = [sys.executable, "app_contribution.py"]
            completed = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True, env=env)
            response = json.loads(completed.stdout)
            self.assertTrue(response["ok"])
            self.assertEqual(response["result"]["data"]["run_id"], result.pipeline_dir.name)
            self.assertEqual(len(response["result"]["items"][0]["artifacts"]), 2)
            env["OPL_PROFILE_WORKSPACE"] = str(root / "output")
            rejected = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True, env=env)
            self.assertFalse(json.loads(rejected.stdout)["ok"])
            self.assertIn("outside", json.loads(rejected.stdout)["error"]["message"])

    def test_json_argument_and_input_failures_are_structured(self):
        import io
        import json
        from contextlib import redirect_stdout
        from agent_old_photo.cli import main
        for args, code in [(["restore", "--json"], 2), (["restore", "/missing/photo.png", "/unused/output", "--json"], 1)]:
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(args), code)
            self.assertEqual(json.loads(output.getvalue())["status"], "failed")

    def test_stage_commands_forward_custom_workspace_to_children(self):
        from unittest.mock import patch
        from agent_old_photo.pipeline import (
            PipelineOptions,
            run_colorize_stage,
            run_extract_stage,
            run_restore_stage,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = build_paths(root / "repo", root / "custom-runtime")
            options = PipelineOptions(root / "input.png", root / "output")
            expected = {"OLD_PHOTO_HOME": str(paths.workspace_dir)}
            with patch("agent_old_photo.pipeline.run_command") as command, patch(
                "agent_old_photo.pipeline.ensure_extract_result", return_value=root / "extract.png"
            ), patch("agent_old_photo.pipeline.find_restore_output", return_value=root / "restore.png"):
                run_extract_stage(paths, root / "input.png", root / "extract", options)
                self.assertEqual(command.call_args.kwargs["env_overrides"], expected)

                run_restore_stage(paths, root / "input.png", root / "restore", options)
                self.assertEqual(
                    command.call_args.kwargs["env_overrides"],
                    {**expected, "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
                )

                run_colorize_stage(paths, root / "input.png", root / "colorized", options)
                self.assertEqual(command.call_args.kwargs["env_overrides"], expected)

    def test_workflow_and_pipeline_import_without_opencv(self):
        import os
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as temporary:
            blocker = Path(temporary)
            (blocker / "cv2.py").write_text("raise RuntimeError('cv2 must stay lazy')\n")
            env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(blocker), str(Path.cwd())))}
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import agent_old_photo.workflow; import agent_old_photo.pipeline; "
                    "print('imports-ok')",
                ],
                cwd=blocker,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stdout.strip(), "imports-ok")


if __name__ == "__main__":
    unittest.main()
