"""Named instances: one comfy-mcp server driving several ComfyUIs.

``COMFY_MCP_INSTANCES`` maps short names to ComfyUI URLs. ``run_workflow``,
``run_template``, ``generate_image``, ``job`` and ``upload_file`` take an
``instance`` argument naming one; for that call only, the verbs
``target._with_target`` already forwards (``run`` / ``run-template`` / ``jobs`` /
``upload``) get that instance's ``--host`` / ``--port``. These lock in:

1. Registry parsing and its loud failures (bad JSON, bad names, bad URLs).
2. The per-call override: scoped, winning over ``COMFYUI_URL``, and gone after.
3. Each routed tool forwarding the instance — submit and poll agreeing — while
   an omitted ``instance`` stays byte-identical to the default.
4. Concurrent calls on different instances never crossing, including through
   ``_in_generate_pool``'s executor.
5. The MCP schema carrying ``instance`` on exactly the routed tools.
6. ``server_info`` listing the configured instances.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from conftest import _OK_STREAM, envelope

from comfy_mcp import server, target

_INSTANCES = {
    "gpu2": "http://gpu2.example:8188",
    "gpu3": "http://gpu2.example:8189",
}
_ROUTED_TOOLS = (
    "run_workflow",
    "run_template",
    "generate_image",
    "job",
    "upload_file",
    # read side: answered BY the named instance (target._INSTANCE_ONLY_VERBS)
    "nodes",
    "search_models",
    "validate_workflow",
    "list_workflow_slots",
    "set_workflow_slot",
    "system_stats",
    "free_memory",
)
_GPU3 = ["--host", "gpu2.example", "--port", "8189"]


@pytest.fixture
def instances(monkeypatch):
    monkeypatch.setenv(target.INSTANCES_ENV, json.dumps(_INSTANCES))


def _target_flags(cmd: list[str]) -> list[str]:
    """The trailing ``--host H --port P`` of a spawned argv, or ``[]``."""
    if "--host" not in cmd:
        return []
    i = cmd.index("--host")
    return cmd[i : i + 4]


# --- registry parsing ------------------------------------------------------


def test_unset_means_no_instances():
    assert target._configured_instances() == {}
    assert target._instances_report() is None


def test_registry_parses_name_to_url_map(instances):
    assert target._configured_instances() == _INSTANCES


def test_registry_invalid_json_raises(monkeypatch):
    monkeypatch.setenv(target.INSTANCES_ENV, "{gpu2: nope")
    with pytest.raises(server.ComfyCliError, match="not valid JSON"):
        target._configured_instances()


def test_registry_must_be_an_object(monkeypatch):
    monkeypatch.setenv(target.INSTANCES_ENV, '["http://gpu2.example:8188"]')
    with pytest.raises(server.ComfyCliError, match="must be a JSON object"):
        target._configured_instances()


@pytest.mark.parametrize("name", ["", "-gpu", "a b", "x" * 65, "default"])
def test_registry_rejects_bad_names(monkeypatch, name):
    monkeypatch.setenv(target.INSTANCES_ENV, json.dumps({name: "http://h:8188"}))
    with pytest.raises(server.ComfyCliError, match="invalid instance name"):
        target._configured_instances()


@pytest.mark.parametrize("url", ["", "   ", 8188, None])
def test_registry_rejects_empty_or_non_string_urls(monkeypatch, url):
    monkeypatch.setenv(target.INSTANCES_ENV, json.dumps({"gpu2": url}))
    with pytest.raises(server.ComfyCliError, match="non-empty URL string"):
        target._configured_instances()


# --- resolution and the per-call override ---------------------------------


@pytest.mark.parametrize("name", ["", "default", "  "])
def test_empty_or_default_selects_no_override(instances, name):
    assert target._resolve_instance(name) is None


def test_resolve_known_instance(instances):
    assert target._resolve_instance("gpu3") == (
        "gpu2.example",
        8189,
        "COMFY_MCP_INSTANCES:gpu3",
    )


def test_unknown_instance_lists_the_configured_ones(instances):
    with pytest.raises(server.ComfyCliError, match="Configured instances: gpu2, gpu3"):
        target._resolve_instance("gpu9")


def test_unknown_instance_with_nothing_configured_says_so():
    with pytest.raises(server.ComfyCliError, match="COMFY_MCP_INSTANCES is unset"):
        target._resolve_instance("gpu2")


def test_instance_url_obeys_the_comfyui_url_rules(monkeypatch):
    """An entry gets every COMFYUI_URL check, and the error names the entry."""
    monkeypatch.setenv(
        target.INSTANCES_ENV, json.dumps({"gpu2": "https://gpu2.example:8188"})
    )
    with pytest.raises(server.ComfyCliError, match=r"COMFY_MCP_INSTANCES\['gpu2'\]"):
        target._resolve_instance("gpu2")


def test_comfyui_url_errors_still_name_comfyui_url(monkeypatch):
    """Sharing the parser did not change the COMFYUI_URL messages."""
    monkeypatch.setenv("COMFYUI_URL", "http://gpu.example:8188/comfyui")
    with pytest.raises(server.ComfyCliError, match="^COMFYUI_URL must not include"):
        target._comfy_target()


def test_use_instance_is_scoped(instances):
    assert target._comfy_target() is None
    with target._use_instance("gpu2"):
        assert target._comfy_target() == (
            "gpu2.example",
            8188,
            "COMFY_MCP_INSTANCES:gpu2",
        )
        with target._use_instance("gpu3"):
            assert target._comfy_target()[1] == 8189
        assert target._comfy_target()[1] == 8188
    assert target._comfy_target() is None


def test_instance_wins_over_comfyui_url_and_default_keeps_it(instances, monkeypatch):
    monkeypatch.setenv("COMFYUI_URL", "http://other.example:9001")
    with target._use_instance("gpu2"):
        assert target._comfy_target()[0] == "gpu2.example"
    with target._use_instance("default"):
        assert target._comfy_target() == ("other.example", 9001, "COMFYUI_URL")


def test_override_reaches_only_target_aware_verbs(instances, patched_run):
    calls = patched_run(envelope(data={}))
    with target._use_instance("gpu3"):
        server._run_comfy("jobs", "status", "abc")
        server._run_comfy("env")
    assert _target_flags(calls[0]["cmd"]) == [
        "--host",
        "gpu2.example",
        "--port",
        "8189",
    ]
    assert _target_flags(calls[1]["cmd"]) == []


def test_lifecycle_guard_ignores_the_registry(instances):
    """Configured instances alone are not a remote: restart stays local-only."""
    target._reject_remote_restart()  # does not raise


# --- the routed tools ------------------------------------------------------


def test_run_workflow_submit_and_job_poll_follow_the_instance(instances, patched_run):
    calls = patched_run(envelope(data={"prompt_id": "p1", "status": "completed"}))

    asyncio.run(server.run_workflow("wf.json", wait=False, instance="gpu3"))
    asyncio.run(server.job(action="status", prompt_id="p1", instance="gpu3"))

    assert calls[-2]["cmd"][4] == "run"
    assert calls[-1]["cmd"][4:7] == ["jobs", "status", "p1"]
    for call in calls[-2:]:
        assert _target_flags(call["cmd"]) == [
            "--host",
            "gpu2.example",
            "--port",
            "8189",
        ]


def test_run_workflow_wait_streams_to_the_instance(instances, patched_stream):
    procs = patched_stream(_OK_STREAM)

    asyncio.run(server.run_workflow("wf.json", instance="gpu2"))

    assert _target_flags(procs[0].cmd) == ["--host", "gpu2.example", "--port", "8188"]


def test_run_template_and_generate_image_follow_the_instance(instances, patched_run):
    """Both submit through ``_in_generate_pool``, which must carry the context."""
    calls = patched_run(envelope(data={"prompt_id": "p1"}))

    asyncio.run(
        server.run_template(
            "image_flux2", params={"prompt": "a cat"}, wait=False, instance="gpu2"
        )
    )
    asyncio.run(server.generate_image("a fox", wait=False, instance="gpu3"))

    assert _target_flags(calls[0]["cmd"]) == [
        "--host",
        "gpu2.example",
        "--port",
        "8188",
    ]
    assert _target_flags(calls[1]["cmd"]) == [
        "--host",
        "gpu2.example",
        "--port",
        "8189",
    ]


def test_upload_file_follows_the_instance(instances, patched_async_run, tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"png")
    procs = patched_async_run(envelope(data={"uploaded": 1}))

    asyncio.run(server.upload_file([str(image)], instance="gpu2"))

    assert procs[0].cmd[4] == "upload"
    assert _target_flags(procs[0].cmd) == [
        "--host",
        "gpu2.example",
        "--port",
        "8188",
    ]


def test_omitted_instance_is_byte_identical(instances, patched_run):
    calls = patched_run(envelope(data={"status": "completed"}))

    asyncio.run(server.job(action="status", prompt_id="p1"))
    asyncio.run(server.job(action="status", prompt_id="p1", instance="default"))

    assert calls[0]["cmd"][4:] == ["jobs", "status", "p1"]
    assert calls[1]["cmd"][4:] == ["jobs", "status", "p1"]


def test_unknown_instance_fails_before_any_spawn(instances, patched_run):
    calls = patched_run(envelope(data={}))

    with pytest.raises(server.ComfyCliError, match="Unknown ComfyUI instance 'gpu9'"):
        asyncio.run(server.job(action="status", prompt_id="p1", instance="gpu9"))

    assert calls == []


def test_concurrent_calls_on_different_instances_do_not_cross(instances, patched_run):
    calls = patched_run(envelope(data={"status": "running"}))

    async def both():
        await asyncio.gather(
            server.job(action="status", prompt_id="on-gpu2", instance="gpu2"),
            server.job(action="status", prompt_id="on-gpu3", instance="gpu3"),
            server.job(action="status", prompt_id="on-default"),
        )

    asyncio.run(both())

    by_id = {call["cmd"][6]: _target_flags(call["cmd"]) for call in calls}
    assert by_id["on-gpu2"][3] == "8188"
    assert by_id["on-gpu3"][3] == "8189"
    assert by_id["on-default"] == []


def test_generate_pool_carries_the_callers_context(instances):
    async def probe():
        with target._use_instance("gpu3"):
            return await server._in_generate_pool(target._comfy_target)

    assert asyncio.run(probe()) == ("gpu2.example", 8189, "COMFY_MCP_INSTANCES:gpu3")


def test_live_job_note_names_the_instance(instances):
    """A timed-out run's handle is only pollable on the instance it ran on."""
    default_note = server._live_job_note("p1")
    with target._use_instance("gpu3"):
        routed_note = server._live_job_note("p1")

    assert "instance" not in default_note
    assert "prompt_id 'p1' on instance 'gpu3'" in routed_note
    for action in ("status", "wait", "watch", "cancel"):
        assert f'job(action="{action}", instance="gpu3")' in routed_note


# --- the read side: lookups answered by the named instance -----------------


@pytest.mark.parametrize(
    "args",
    [
        ("nodes", "search", "KSampler"),
        ("nodes", "show", "KSampler"),
        ("validate", "--workflow", "wf.json"),
        ("workflow", "slots", "wf.json"),
        ("workflow", "set-slot", "wf.json", "3.seed=1"),
        ("models", "search", "--text", "flux"),
        ("models", "list-folders"),
        ("system-stats",),
        ("free", "--unload-models"),
    ],
)
def test_lookup_verbs_follow_a_named_instance_only(instances, monkeypatch, args):
    """COMFYUI_URL never reaches them (upstream behavior); a named instance does."""
    monkeypatch.setenv("COMFYUI_URL", "http://other.example:9001")
    assert target._with_target(args) == args
    with target._use_instance("gpu3"):
        assert target._with_target(args) == (*args, *_GPU3)


@pytest.mark.parametrize(
    "args", [("workflow", "notes", "wf.json"), ("node", "install", "x"), ("env",)]
)
def test_verbs_without_host_flags_are_never_forwarded(instances, args):
    with target._use_instance("gpu3"):
        assert target._with_target(args) == args


def test_lookup_tools_ask_the_named_instance(instances, patched_run, tmp_path):
    workflow = tmp_path / "wf.json"
    workflow.write_text("{}")
    calls = patched_run(envelope(data={"valid": True}))

    server.nodes(action="search", query="KSampler", instance="gpu3")
    server.search_models(query="flux", instance="gpu3")
    server.validate_workflow(str(workflow), instance="gpu3")
    server.list_workflow_slots(str(workflow), instance="gpu3")
    server.set_workflow_slot(str(workflow), ["3.seed=1"], instance="gpu3")
    server.nodes(action="search", query="KSampler")

    verbs = [c["cmd"][4:6] for c in calls]
    assert ["nodes", "search"] in verbs and ["workflow", "set-slot"] in verbs
    for call in calls[:-1]:
        assert call["cmd"][-4:] == _GPU3, call["cmd"]
    assert "--host" not in calls[-1]["cmd"]


def test_system_stats_on_an_instance_carries_no_divergence_note(
    instances, monkeypatch, patched_run
):
    """Asked directly, the numbers ARE that instance's: no comfy_target_note."""
    monkeypatch.setenv("COMFYUI_URL", "http://other.example:9001")
    calls = patched_run(envelope(data={"devices": [], "system": {}}))

    on_instance = server.system_stats(instance="gpu3")
    default = server.system_stats()
    server.free_memory(instance="gpu3")

    assert "comfy_target_note" not in on_instance
    assert "comfy_target_note" in default  # COMFYUI_URL divergence still reported
    assert calls[0]["cmd"][-4:] == _GPU3
    assert "--host" not in calls[1]["cmd"]
    assert calls[2]["cmd"][4] == "free" and calls[2]["cmd"][-4:] == _GPU3


def test_old_comfy_cli_without_host_on_the_verb_says_so(instances, patched_run):
    patched_run(
        envelope(
            ok=False,
            error={
                "code": "usage_error",
                "message": "No such option: --host",
                "hint": "run `comfy system-stats --help`",
            },
        ),
        returncode=2,
    )

    with pytest.raises(
        server.ComfyCliError, match="system_stats cannot ask instance 'gpu2'"
    ):
        server.system_stats(instance="gpu2")


def test_sync_tool_gets_the_instance_through_mcp(instances, patched_run):
    """The real MCP path for a sync tool: argument accepted, routed, not leaked."""
    calls = patched_run(envelope(data=[]))

    asyncio.run(
        server.mcp.call_tool(
            "nodes", {"action": "search", "query": "KSampler", "instance": "gpu3"}
        )
    )
    asyncio.run(server.mcp.call_tool("nodes", {"action": "search", "query": "x"}))

    assert calls[0]["cmd"][-4:] == _GPU3
    assert "--host" not in calls[1]["cmd"]
    assert target._INSTANCE_OVERRIDE.get() is None


def test_instance_host_is_allowed_for_object_info_only_in_scope(instances, monkeypatch):
    """comfy-cli reads /object_info off-box only for a listed host: list just this one."""
    monkeypatch.delenv(target.OBJECT_INFO_ALLOW_HOSTS_ENV, raising=False)
    assert target.OBJECT_INFO_ALLOW_HOSTS_ENV not in server._comfy_env()
    with target._use_instance("gpu3"):
        assert server._comfy_env()[target.OBJECT_INFO_ALLOW_HOSTS_ENV] == "gpu2.example"

    monkeypatch.setenv(target.OBJECT_INFO_ALLOW_HOSTS_ENV, "lab.example, GPU2.example")
    with target._use_instance("gpu2"):
        # inherited list kept; the host is not listed twice (case-insensitive)
        assert (
            server._comfy_env()[target.OBJECT_INFO_ALLOW_HOSTS_ENV]
            == "lab.example,GPU2.example"
        )
    assert (
        server._comfy_env()[target.OBJECT_INFO_ALLOW_HOSTS_ENV]
        == "lab.example, GPU2.example"
    )


def test_lookup_spawn_carries_the_allowlisted_host(instances, monkeypatch, patched_run):
    monkeypatch.delenv(target.OBJECT_INFO_ALLOW_HOSTS_ENV, raising=False)
    calls = patched_run(envelope(data=[]))

    server.nodes(action="search", query="KSampler", instance="gpu3")
    server.nodes(action="search", query="KSampler")

    assert calls[0]["env"][target.OBJECT_INFO_ALLOW_HOSTS_ENV] == "gpu2.example"
    assert target.OBJECT_INFO_ALLOW_HOSTS_ENV not in calls[1]["env"]


# --- MCP surface -----------------------------------------------------------


def test_schema_carries_instance_on_exactly_the_routed_tools():
    tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}

    for name, tool in tools.items():
        props = tool.input_schema.get("properties", {})
        if name in _ROUTED_TOOLS:
            assert props["instance"]["type"] == "string", name
            assert props["instance"]["default"] == "", name
            assert "instance" not in tool.input_schema.get("required", []), name
            assert "ctx" not in props, name  # Context is still injected, not exposed
        else:
            assert "instance" not in props, name


def test_routed_tools_keep_their_own_parameters():
    tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}

    assert tools["run_workflow"].input_schema["required"] == ["workflow_path"]
    assert set(tools["job"].input_schema["properties"]) == {
        "action",
        "prompt_id",
        "timeout_seconds",
        "instance",
    }


def _patch_env_for_server_info(monkeypatch, patched_run):
    patched_run(envelope(data={"running": False}))
    monkeypatch.setattr(server, "MIN_COMFY_CLI_VERSION", None)
    monkeypatch.setattr(server, "_detect_comfy_cli_version", lambda: "1.13.0")


def test_server_info_lists_instances(instances, monkeypatch, patched_run):
    _patch_env_for_server_info(monkeypatch, patched_run)

    result = server.server_info()

    assert result["instances"] == {
        "gpu2": "gpu2.example:8188",
        "gpu3": "gpu2.example:8189",
    }
    assert "comfy_target" not in result  # the default target is still local


def test_server_info_omits_instances_when_unset(monkeypatch, patched_run):
    _patch_env_for_server_info(monkeypatch, patched_run)

    assert "instances" not in server.server_info()


def test_server_info_reports_bad_registry_and_entries_as_data(monkeypatch, patched_run):
    _patch_env_for_server_info(monkeypatch, patched_run)
    monkeypatch.setenv(target.INSTANCES_ENV, "not json")
    assert "error" in server.server_info()["instances"]

    monkeypatch.setenv(
        target.INSTANCES_ENV,
        json.dumps({"ok": "http://h.example:8188", "bad": "https://h.example"}),
    )
    report = server.server_info()["instances"]
    assert report["ok"] == "h.example:8188"
    assert "error" in report["bad"]
