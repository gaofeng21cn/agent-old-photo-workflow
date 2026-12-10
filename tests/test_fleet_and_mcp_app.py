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
