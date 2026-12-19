"""The Wren terminal speaks the bounded Jetson protocol, never a provider API."""
import io
import json
import sys
from unittest.mock import MagicMock

import pytest

from freehand import cli
from freehand.integrations import wren


READY = dict(type="ready", version=1, model="wren-206", job="730", load_s=12.0)


def reply(text, seconds=0.5):
    data = text.encode("utf-8")
    return [*(dict(type="byte", value=b) for b in data),
            dict(type="done", tokens=len(data), ttft_s=3.5, decode_s=seconds, peak_mib=2098, expert_mib=928)]


@pytest.fixture
def launch(monkeypatch):
    popen = MagicMock()
    monkeypatch.setattr(wren.subprocess, "Popen", popen)
    worker = popen.return_value.__enter__.return_value
    worker.wait.return_value = 0
    worker.poll.return_value = 0

    def prepare(*events, ready=READY):
        worker.stdout = io.StringIO("".join(json.dumps(obj) + "\n" for obj in (ready, *events)))
        return worker

    return prepare, popen


def test_json_does_not_contact_provider_or_put_prompt_in_slurm_arguments(launch, capsys, isolated_home):
    prepare, popen = launch
    worker = prepare(*reply("é!"))
    prompt = "a\n$(not a command) é"
    assert cli.main(["wren", "--json", "-n", "3", "-t", "0.5", "--seed", "45", prompt]) == 0
    cmd, = popen.call_args.args
    assert cmd[0] == "srun" and "--partition=jetson" in cmd and "--export=NONE" in cmd
    assert prompt not in str(popen.call_args) and not (isolated_home / "sessions").exists()
    request = json.loads(worker.stdin.write.call_args.args[0])
    assert request == dict(prompt=prompt, limit=3, temperature=0.5, seed=45)
    output = json.loads(capsys.readouterr().out)
    assert output["text"] == "é!" and output["tokens"] == 3 and output["token_unit"] == "byte"
    assert output["tokens_per_second"] == 4.0  # two intervals, no prefix or model load
    assert output["ttft_s"] == 3.5 and output["peak_cuda_mib"] == 2098
    worker.stdin.close.assert_called_once()
    worker.terminate.assert_not_called()


def test_stdin_control_sequences_and_byte_throughput(launch, monkeypatch, capsys):
    prepare, _ = launch
    text = "é\x1b[2J\x9b\r!"
    count = len(text.encode())
    worker = prepare(*reply(text))
    monkeypatch.setattr(sys, "stdin", io.StringIO("Full prompt\n"))
    assert cli.main(["wren", "-n", str(count)]) == 0
    assert json.loads(worker.stdin.write.call_args.args[0])["prompt"] == "Full prompt\n"
    out, err = capsys.readouterr()
    assert out == "é[2J!\n"
    assert f"{(count - 1) / 0.5:.1f} tok/s" in err and "first 3.50s" in err and "CUDA peak 2098 MiB" in err


def test_reuse_worker_and_skip_empty_prefix(launch, monkeypatch, capsys):
    prepare, popen = launch
    worker = prepare(*reply("X", 0), *reply("Y", 0))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    lines = iter(["", "a", "b", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert cli.main(["wren", "-n", "1"]) == 0
    out, err = capsys.readouterr()
    assert out == "X\nY\n" and err.count("tok/s n/a") == 2
    assert [json.loads(c.args[0])["prompt"] for c in worker.stdin.write.call_args_list] == ["a", "b"]
    popen.assert_called_once()
    worker.stdin.close.assert_called_once()


@pytest.mark.parametrize("extra", [["-n", "0"], ["-n", "2049"], ["-t", "nan"], ["--seed", "-1"]])
def test_reject_before_allocating(launch, extra):
    _, popen = launch
    assert cli.main(["wren", *extra, "test"]) == 2
    assert cli.main(["--credits", "on", "wren", "test"]) == 2
    assert cli.main(["wren", "é" * 2049]) == 2
    popen.assert_not_called()


@pytest.mark.parametrize("events", [[], [{"type": "byte", "value": 256}], reply("a", -1), reply("abc")])
def test_bad_stream_releases_allocation(launch, events, capsys):
    prepare, popen = launch
    worker = prepare(*events)
    worker.poll.return_value = None
    assert cli.main(["wren", "-n", "1", "--json", "x"]) == 2
    assert not capsys.readouterr().out
    popen.assert_called_once()
    worker.terminate.assert_called_once()


def test_interrupt_during_stream_releases_allocation(launch):
    prepare, _ = launch
    worker = prepare()
    worker.poll.return_value = None
    worker.stdin.write.side_effect = KeyboardInterrupt
    assert cli.main(["wren", "x"]) == 130
    worker.terminate.assert_called_once()


def test_node_events_match_cli_without_torch_or_gpu(launch, monkeypatch, capsys):
    """The optional node script and the stdlib client must agree on the decode interval and byte counts."""
    import importlib.util
    from pathlib import Path
    import warnings

    worker_path = Path(__file__).parents[1] / "scripts" / "wren-jetson" / "serve.py"
    spec = importlib.util.spec_from_file_location("worker", worker_path)
    node = importlib.util.module_from_spec(spec)
    torch, paged = MagicMock(), MagicMock()
    torch.inference_mode.return_value.side_effect = lambda fn: fn
    torch.cuda.max_memory_allocated.return_value = 3 * 2**20
    torch.argmax.return_value.item.side_effect = [0xc3, 0xa9, 33]
    paged.seed.return_value = paged.step.return_value = ([object()], {"patches": 1})
    with monkeypatch.context() as patch, warnings.catch_warnings():
        patch.setitem(sys.modules, "torch", torch)
        patch.setitem(sys.modules, "paged", paged)
        spec.loader.exec_module(node)
    node.time = MagicMock()
    node.time.monotonic.side_effect = [0.0, 1.0, 1.2, 1.5]
    reader = MagicMock(misses=5, expert_bytes=2**20)
    request = dict(prompt="go", limit=3, temperature=0, seed=0)
    assert node.valid(request) and not node.valid(dict(request, prompt="é" * 2049))
    node.complete(object(), reader, request)
    reader.reset.assert_called_once()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    prepare, _ = launch
    prepare(*events)
    assert cli.main(["wren", "go", "-n", "3", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["text"] == "é!" and result["tokens_per_second"] == 4.0
    assert (result["ttft_s"], result["peak_cuda_mib"], result["expert_read_mib"]) == (1.0, 3.0, 5.0)
