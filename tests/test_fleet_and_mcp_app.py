from __future__ import annotations

import json
from pathlib import Path

from agent_old_photo.cli import main
from agent_old_photo.fleet_backend import run_fleet_restore
from agent_old_photo.mcp_app_server import WORKBENCH_URI, handle_rpc_request


def test_fleet_restore_delegates_to_opl_image_lab_and_writes_verifiable_result(tmp_path: Path, capsys) -> None:
    src_img = tmp_path / "vintage_portrait.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\nfake-original")
    out_root = tmp_path / "outputs"

    res = run_fleet_restore(
        input_path=src_img,
        output_root=out_root,
        profile="qwen-image-edit",
        colorize=True,
        transport_fn=lambda **kwargs: b"\x89PNG\r\n\x1a\nfake-restored-colorized",
    )
    assert res.status == "success"
    assert res.parameters["backend"] == "opl-image-lab-fleet"
    assert res.parameters["model_family"] == "Qwen-Image-Edit-2509"
    assert (res.pipeline_dir / "result.json").is_file()

    # Standard CLI inspect & review read back the Fleet run result seamlessly
    rc = main(["review", str(res.pipeline_dir), "--json"])
    assert rc == 0
    reviewed = json.loads(capsys.readouterr().out)
    assert reviewed["state"] == "ready"
    stages = [a["stage"] for a in reviewed["items"][0]["artifacts"]]
    assert stages == ["original", "colorized"]


def test_mcp_app_server_exposes_mcp_app_html_and_run_inspection(tmp_path: Path) -> None:
    src_img = tmp_path / "family_1988.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\norig")
    res = run_fleet_restore(
        input_path=src_img,
        output_root=tmp_path / "runs",
        profile="flux-kontext",
        dry_run=True,
    )

    res_read = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": WORKBENCH_URI}})
    assert res_read is not None
    contents = res_read["result"]["contents"][0]
    assert contents["mimeType"] == "text/html;profile=mcp-app"
    assert 'data-opl-family="opl-apps"' in contents["text"]

    call_res = handle_rpc_request({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "photo_restore_inspect_run",
            "arguments": {"result_path": str(res.pipeline_dir), "include_thumbnails": True},
        },
    })
    assert call_res is not None
    assert call_res["result"]["isError"] is False
    art = call_res["result"]["structuredContent"]["items"][0]["artifacts"][0]
    assert art["preview_data_uri"].startswith("data:image/png;base64,")


def test_imread_color_upright_and_failed_fleet_persistence(tmp_path: Path) -> None:
    from PIL import Image
    import pytest
    from agent_old_photo.results import read_result
    from agent_old_photo.workflow import imread_color_upright

    # SM-007: Normal RGB image without EXIF rotation tag (orientation None / 1) decodes cleanly to BGR
    img_path = tmp_path / "upright.png"
    Image.new("RGB", (12, 8), (200, 100, 50)).save(img_path, format="PNG")
    bgr = imread_color_upright(img_path)
    assert bgr is not None
    assert bgr.shape == (8, 12, 3)
    assert tuple(int(v) for v in bgr[0, 0]) == (50, 100, 200)

    # SM-019: Collision-free run directories + failed transport persists status="failed" result.json
    out_root = tmp_path / "fleet_runs"
    r1 = run_fleet_restore(input_path=img_path, output_root=out_root, dry_run=True)
    r2 = run_fleet_restore(input_path=img_path, output_root=out_root, dry_run=True)
    assert r1.pipeline_dir != r2.pipeline_dir

    def boom(**_kw):
        raise RuntimeError("simulated remote GPU timeout")

    with pytest.raises(RuntimeError, match="simulated remote GPU timeout"):
        run_fleet_restore(input_path=img_path, output_root=out_root, transport_fn=boom)

    failed_dirs = sorted(p for p in out_root.iterdir() if p not in (r1.pipeline_dir, r2.pipeline_dir))
    assert len(failed_dirs) == 1
    persisted = read_result(failed_dirs[0])
    assert persisted["status"] == "failed"
    assert "simulated remote GPU timeout" in persisted["error"]


def test_fleet_restore_prewrites_running_checkpoint_and_cli_json_catches_runtime_error(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    from agent_old_photo import fleet_backend
    from agent_old_photo.results import read_result

    src_img = tmp_path / "photo.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\nsample")
    out_root = tmp_path / "runs"
    observed_running: list[str] = []

    def observe_and_interrupt(**_kw):
        run_dirs = list(out_root.iterdir())
        assert len(run_dirs) == 1
        live = read_result(run_dirs[0])
        observed_running.append(live["status"])
        raise KeyboardInterrupt("operator cancelled")

    import pytest
    with pytest.raises(KeyboardInterrupt):
        run_fleet_restore(input_path=src_img, output_root=out_root, transport_fn=observe_and_interrupt)
    assert observed_running == ["running"]
    interrupted_doc = read_result(next(out_root.iterdir()))
    assert interrupted_doc["status"] == "interrupted"

    monkeypatch.setattr(fleet_backend, "_default_fleet_edit_transport", lambda **_kw: (_ for _ in ()).throw(RuntimeError("unreachable test endpoint")))
    rc = main(["fleet-restore", str(src_img), str(tmp_path / "cli_runs"), "--json"])
    assert rc == 1
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["status"] == "failed"
    assert err_json["error"]["code"] == "RuntimeError"
