"""Exercise source-loaded task policy without an installed Ascend toolchain."""
import ast
import ctypes
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.backend("none")


@pytest.fixture(scope="module")
def policy():
    source = Path(__file__).resolve().parents[2] / "backend" / "compiler.py"
    tree = ast.parse(source.read_text())
    names = {"_parse_task_control_metadata",
             "_set_bisheng_mllvm_option", "_task_control_bisheng_options",
             "_parse_linalg_metadata", "_parse_ttir_metadata", "_drop_get_next_task",
             "_bmu_mix_compile_options",
             "_finalize_program_launch_policy", "get_auto_bind_sub_block_option",
             "linalg_to_bin_enable_npu_compile_910_95"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    utils = source.with_name("utils.py")
    a6_resolver = next(node for node in ast.parse(utils.read_text()).body
                       if isinstance(node, ast.FunctionDef) and node.name == "is_a6_target_arch")
    namespace = {"re": re, "subprocess": subprocess,
                 "Path": Path, "os": os, "tempfile": tempfile, "ctypes": ctypes, "shlex": shlex,
                 "_get_auto_blockify_blacklist_reasons": lambda _ir: []}
    exec(compile(ast.Module(body=[a6_resolver, *nodes], type_ignores=[]), str(source), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def metadata(**kwargs):
    return dict(target=SimpleNamespace(arch="Ascend960"), **kwargs)


@pytest.mark.parametrize("enabled", [False, True])
def test_backend_switch_is_independent(policy, enabled):
    data = metadata(enable_early_start=enabled, parallel_mode="simd")
    policy._parse_task_control_metadata("module {}", data)
    options = policy._task_control_bisheng_options(data)
    assert f"--early-start-enable={str(enabled).lower()}" in options.split()
    assert not data.get("enable_auto_early_start")
    assert not data.get("enable_bmu_plan")
    assert "cce-insert-wait-prev-task-enable" not in options


def test_auto_mode_removes_barrier_and_enables_ring(policy):
    data = metadata(enable_auto_early_start=True, disable_hivm_kernel_end_barrier=False)
    policy._parse_task_control_metadata("module {}", data)
    assert data["enable_bmu_plan"] is True
    assert data["disable_hivm_kernel_end_barrier"] is True
    assert data["disable_auto_blockify_loop"] is True
    assert data["set_workspace_multibuffer"] == 0
    assert "--cce-insert-wait-prev-task-enable=false" in policy._task_control_bisheng_options(data)


@pytest.mark.parametrize("text", [
    "hivm.hir.wait_prev_task[#hivm.pipe<PIPE_S>]",
    '\"hivm.hir.wait_prev_task\"() {pipe = #hivm.pipe<PIPE_S>} : () -> ()',
    'module attributes {hivm.task_overlap = "depends"} {}',
])
def test_manual_wait_and_dependency_override_auto(policy, text):
    data = metadata(enable_early_start=True, enable_auto_early_start=True)
    policy._parse_task_control_metadata(text, data)
    assert data["enable_auto_early_start"] is False
    assert not data.get("disable_hivm_kernel_end_barrier")
    options = policy._task_control_bisheng_options(data)
    assert "--early-start-enable=true" in options.split()
    assert ("--cce-insert-wait-prev-task-enable=false" in options.split()) == data["has_wait_prev_task"]


def test_comments_do_not_disable_auto(policy):
    data = metadata(enable_auto_early_start=True)
    policy._parse_task_control_metadata('// hivm.hir.wait_prev_task\n// hivm.task_overlap = "depends"', data)
    assert data["enable_auto_early_start"] is True


@pytest.mark.parametrize("text", [
    "-mllvm -cce-insert-wait-prev-task-enable=true -mllvm -other=1",
    "-mllvm --cce-insert-wait-prev-task-enable true -mllvm -other=1",
    "--cce-insert-wait-prev-task-enable=true -mllvm -other=1",
])
def test_manual_wait_overrides_backend_wait_option(policy, text):
    data = metadata(bisheng_options=text, enable_early_start=True)
    policy._parse_task_control_metadata("hivm.hir.wait_prev_task [<PIPE_S>]", data)
    tokens = policy._task_control_bisheng_options(data).split()
    assert tokens.count("--cce-insert-wait-prev-task-enable=false") == 1
    assert not any("wait-prev-task-enable=true" in token for token in tokens)
    assert "-other=1" in tokens
    assert tokens.count("-mllvm") == 3


@pytest.mark.parametrize(("mix_mode", "unit_flag", "expected_unit_flag"), [
    ("aiv", None, None),
    ("aic", None, None),
    ("mix", None, False),
    ("mix", True, True),
])
def test_a6_simd_enables_bmu_and_early_start_by_default(policy, mix_mode, unit_flag, expected_unit_flag):
    data = metadata(parallel_mode="simd", mix_mode=mix_mode, unit_flag=unit_flag)
    policy._parse_task_control_metadata("module {}", data)
    assert data["enable_bmu_plan"] is True
    assert data["enable_auto_early_start"] is True
    assert data["enable_early_start"] is True
    assert data["disable_hivm_kernel_end_barrier"] is True
    assert data["disable_auto_blockify_loop"] is True
    assert data["set_workspace_multibuffer"] == 0
    assert data["unit_flag"] is expected_unit_flag


@pytest.mark.parametrize(("overrides", "text"), [
    ({"enable_auto_early_start": False}, "module {}"),
    ({"enable_bmu_plan": False}, "module {}"),
    ({"parallel_mode": "mix_simd_simt"}, "module {}"),
    ({"target": SimpleNamespace(arch="Ascend950")}, "module {}"),
    ({}, 'module attributes {hivm.task_overlap = "depends"} {}'),
    ({}, "hivm.hir.wait_prev_task[#hivm.pipe<PIPE_S>]"),
])
def test_ineligible_kernels_keep_explicit_task_policy(policy, overrides, text):
    data = metadata(parallel_mode="simd")
    data.update(overrides)
    policy._parse_task_control_metadata(text, data)
    assert not data.get("enable_bmu_plan")
    assert not data.get("enable_auto_early_start")
    assert not data.get("disable_hivm_kernel_end_barrier")


def test_absent_wait_preserves_backend_default(policy):
    data = metadata()
    policy._parse_task_control_metadata("module {}", data)
    assert policy._task_control_bisheng_options(data) is None


def test_explicit_conservative_wait_disables_backend_wait(policy):
    text = 'module attributes {mix_mode = "aiv", parallel_mode = "simd"} {\n func.func @kernel() { return }\n}'
    data = metadata(enable_conservative_task_wait=True,
                    bisheng_options="-mllvm --cce-insert-wait-prev-task-enable=true -mllvm -other=1")
    _, result = policy._parse_linalg_metadata(text, data)
    assert result["conservative_task_wait"] is True
    assert not result.get("enable_auto_early_start")
    assert not result.get("enable_bmu_plan")
    assert shlex.split(policy._task_control_bisheng_options(result)) == [
        "-mllvm", "-other=1", "-mllvm", "--cce-insert-wait-prev-task-enable=false",
    ]


@pytest.mark.parametrize("arch", ["Ascend950", "Ascend910B1"])
@pytest.mark.parametrize("text", ["module {}", 'module attributes {hivm.task_overlap = "depends"} {}'])
def test_non_a6_does_not_enable_task_control(policy, arch, text):
    data = metadata(enable_bmu_plan=True, enable_early_start=True, enable_auto_early_start=True,
                    enable_conservative_task_wait=True)
    data["target"].arch = arch
    policy._parse_task_control_metadata(text, data)
    assert data["enable_early_start"] is None
    assert data["enable_auto_early_start"] is None
    assert data["enable_conservative_task_wait"] is None
    assert policy._task_control_bisheng_options(data) is None


@pytest.mark.parametrize("kind", ["linalg", "ttir"])
def test_both_compilation_routes_apply_priority(policy, kind):
    data = metadata(enable_early_start=True, enable_auto_early_start=True)
    if kind == "linalg":
        text = 'module attributes {mix_mode = "aiv", parallel_mode = "simd", hivm.task_overlap = "depends"} {\n func.func @kernel() { return }\n}'
        _, result = policy._parse_linalg_metadata(text, data)
    else:
        text = 'module attributes {hivm.task_overlap = "depends"} {\n tt.func public @kernel() { tt.return }\n}'
        result = policy._parse_ttir_metadata(text, data)
    assert result["enable_auto_early_start"] is False
    assert result["enable_early_start"] is True


@pytest.mark.parametrize("task_request", [
    "hivm.hir.get_next_task",
    "hivm.hir.get_next_task[#hivm.tcore_type<aiv>]",
    '\"hivm.hir.get_next_task\"() {tcore_type = #hivm.tcore_type<aiv>} : () -> ()',
])
def test_temporary_request_filter_keeps_wait(policy, task_request):
    source = 'module {\n  func.func @kernel() {\n    ' + task_request + '\n    hivm.hir.wait_prev_task[#hivm.pipe<PIPE_S>]\n    return\n  }\n}\n'
    result = policy._drop_get_next_task(source)
    assert "get_next_task" not in result
    assert "hivm.hir.wait_prev_task[#hivm.pipe<PIPE_S>]" in result
    assert result.endswith("  }\n}\n")
    assert policy._drop_get_next_task(result) == result


def test_temporary_filter_preserves_other_ir(policy):
    source = '// hivm.hir.get_next_task\nfunc.func @kernel() {\n  hivm.hir.get_next_task_other\n  return\n}\n'
    assert policy._drop_get_next_task(source) == source


@pytest.mark.parametrize("diagnostic", [
    None,
    "error: bmu plan: capacity",
    "error: bmu sync: invalid shared access or insufficient event IDs",
    "error: BMU LLVM contract: launch manifest was lost during lowering",
])
@pytest.mark.parametrize("auto_mode", [False, True])
def test_public_compiler_invokes_bishengir_once(policy, monkeypatch, diagnostic, auto_mode):
    namespace = policy.linalg_to_bin_enable_npu_compile_910_95.__globals__
    raw = ast.parse((Path(__file__).resolve().parents[2] / "backend/compiler.py").read_text())
    function = next(n for n in raw.body if isinstance(n, ast.FunctionDef) and
                    n.name == "linalg_to_bin_enable_npu_compile_910_95")
    keys = {n.slice.value for n in ast.walk(function) if isinstance(n, ast.Subscript) and
            isinstance(n.value, ast.Name) and n.value.id == "metadata" and
            isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)}
    data = {key: None for key in keys}
    data.update(metadata(enable_auto_early_start=auto_mode, enable_bmu_plan=True, enable_early_start=True,
                         set_workspace_multibuffer=3, disable_auto_blockify_loop=False,
                         disable_hivm_kernel_end_barrier=False, program_grid_transforms=None,
                         program_grid_mapping_applied=False, row_coalescing_applied=False,
                         has_auto_blockify_blacklist_op=False, enable_auto_bind_sub_block=None))
    source = 'module attributes {mix_mode = "aiv", parallel_mode = "simd"} {\n func.func @kernel() { return }\n}'
    options = SimpleNamespace(debug=False, target_arch="Ascend960", is_pure_simt=False)
    stubs = {
        "get_common_bishengir_compile_options": lambda _metadata: [],
        "_check_bishengir_api_change": lambda: True,
        "_is_auto_map_parallel_blocks_enabled": lambda: True,
        "NPUUtils": lambda: SimpleNamespace(
            has_device_limit=lambda: False, get_aicore_num=lambda: 36, get_aivector_core_num=lambda: 72
        ),
        "is_cann_version_at_least": lambda *_args: True,
        "force_disable_ffts": lambda _arch: False,
        "_is_ascend_sanitizer_enabled": lambda: False,
        "_is_debug_line_info_disabled": lambda: True,
        "_enable_msdebug": lambda: False,
        "_enable_print_ub_bits": lambda: False,
        "_get_npucompiler_path": lambda: ("bishengir-compile", {}),
        "_full_row_copy_compile_options": lambda *_args: [],
        "knobs": SimpleNamespace(autotuning=SimpleNamespace(print=False)),
    }
    for key, value in stubs.items():
        monkeypatch.setitem(namespace, key, value)
    before = data.copy()
    commands = []
    compiler_errors = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["check"] is True
        assert Path(command[1]).read_text() == source
        if diagnostic is not None:
            error = subprocess.CalledProcessError(1, command, stderr=diagnostic.encode())
            compiler_errors.append(error)
            raise error
        Path(command[-1] + ".o").write_bytes(b"compiled")
        # An older compiler can return a valid object with this status line.
        stderr = b"[BMU_PLAN_FALLBACK] local allocation plan was rejected"
        return subprocess.CompletedProcess(command, 0, stdout=b"UB size = 512 bits", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", run)
    if diagnostic is None:
        assert policy.linalg_to_bin_enable_npu_compile_910_95(source, data, options) == b"compiled"
        assert data["required_ub_bits"] == 512
        assert data["enable_bmu_plan"] is True
        assert data["set_workspace_multibuffer"] == 0
    else:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            policy.linalg_to_bin_enable_npu_compile_910_95(source, data, options)
        assert caught.value is compiler_errors[0]
        assert data == before
    assert len(commands) == 1
    command = commands[0]
    assert "--custom-aic-number=36" in command
    assert "--custom-aiv-number=72" in command
    assert "--enable-bmu-plan=True" in command
    assert f"--enable-auto-early-start={auto_mode}" in command
    assert "--set-workspace-multibuffer=0" in command
    assert ("--enable-auto-blockify-loop" in command) == (not auto_mode)
    assert any("--early-start-enable=true" in arg for arg in command)


@pytest.mark.parametrize("slices", [16, 24, 32])
@pytest.mark.parametrize("auto_mode", [False, True])
def test_bmu_plan_forwards_mix_layout_without_forcing_auto(policy, slices, auto_mode):
    data = metadata(enable_bmu_plan=True, enable_auto_early_start=auto_mode,
                    bmu_mix_static_ub_slices=slices)
    policy._parse_task_control_metadata("module {}", data)
    assert data["enable_bmu_plan"] is True
    assert data["enable_auto_early_start"] is auto_mode
    assert bool(data.get("disable_hivm_kernel_end_barrier")) is auto_mode
    assert data["set_workspace_multibuffer"] == 0
    expected = [] if auto_mode else [f"--bmu-mix-static-ub-slices={slices}"]
    assert policy._bmu_mix_compile_options(data) == expected


@pytest.mark.parametrize("slices", [True, 0, 48])
def test_bmu_plan_rejects_invalid_layout_options(policy, slices):
    with pytest.raises(ValueError):
        policy._parse_task_control_metadata(
            "module {}", metadata(enable_bmu_plan=True, bmu_mix_static_ub_slices=slices))


def test_disabled_bmu_plan_does_not_forward_mix_layout(policy):
    data = metadata(enable_bmu_plan=False, bmu_mix_static_ub_slices=0)
    policy._parse_task_control_metadata("module {}", data)
    assert policy._bmu_mix_compile_options(data) == []


def test_bmu_plan_keeps_manual_wait_and_dependency_priority(policy):
    manual = metadata(enable_bmu_plan=True, enable_auto_early_start=True)
    policy._parse_task_control_metadata("hivm.hir.wait_prev_task[#hivm.pipe<PIPE_S>]", manual)
    assert manual["has_wait_prev_task"] and not manual["enable_auto_early_start"]
    assert manual["enable_bmu_plan"] and not manual.get("conservative_task_wait")
    dependent = metadata(enable_bmu_plan=True, enable_auto_early_start=True)
    policy._parse_task_control_metadata('module attributes {hivm.task_overlap = "depends"} {}', dependent)
    assert dependent["conservative_task_wait"] and not dependent["enable_auto_early_start"]
    assert dependent["enable_bmu_plan"]


@pytest.mark.parametrize("slices", [0, 48, -1, "unused"])
def test_auto_early_start_uses_full_segment(policy, slices):
    data = metadata(enable_auto_early_start=True, bmu_mix_static_ub_slices=slices)
    policy._parse_task_control_metadata("module {}", data)
    assert data["enable_bmu_plan"] is True
    assert policy._bmu_mix_compile_options(data) == []


def test_backend_early_start_keeps_ordinary_bmu_layout(policy):
    data = metadata(enable_early_start=True, enable_bmu_plan=True,
                    bmu_mix_static_ub_slices=16)
    policy._parse_task_control_metadata("module {}", data)
    assert not data.get("enable_auto_early_start")
    assert policy._bmu_mix_compile_options(data) == ["--bmu-mix-static-ub-slices=16"]
