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


def test_node_events_match_cli_without_torch_or_gpu(launch, monkeypatch, capsys, tmp_path):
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
    assert node.checkpoint("wren-206")[1] == "20261201-234729-178f"
    with pytest.raises(ValueError, match="Unknown Wren model"):
        node.checkpoint("unknown")
    node.MODELS = tmp_path
    (tmp_path / "220").mkdir()
    receipt = dict(run="20261209-020412-0763", numel=9916762930, step=115539, sha256="f" * 64, dtype="bf16")
    export = tmp_path / "220" / "receipt.json"
    export.write_text(json.dumps(receipt))
    assert node.checkpoint("wren-220") == (export.parent, receipt["run"], receipt["sha256"], receipt["step"])
    export.write_text(json.dumps(dict(receipt, run="20261201-234729-178f")))
    with pytest.raises(ValueError, match="10B"):
        node.checkpoint("wren-220")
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


def terminal(tmp_path, staged):
    from freehand import session, ui
    from test_model_menu import setup_menu

    setup_menu()
    session.save_setting("wren_jetson", staged)
    return ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)


def test_model_rows_lazy_reuse_release_and_no_cloud_transcript(tmp_path, launch, monkeypatch):
    from freehand import session
    from test_model_menu import LABELS

    prepare, popen = launch
    app = terminal(tmp_path, ["wren-4b"])
    agent = app.agent
    defaults = session.read_settings()
    old_model = app.footer_parts()[0]
    prefix = "The capital of @unread.txt is "
    monkeypatch.setattr(agent, "submit", lambda *_: pytest.fail("Wren dispatched an agent turn"))
    monkeypatch.setattr(app, "compose", lambda *_: pytest.fail("Wren looked up attachments or @files"))
    transcript = list(agent.items)
    selections = iter([4, None, 5])

    def choose(title, rows, **kwargs):
        assert title == "Model"
        assert [label for label, note in rows] == [*LABELS, "[jetson] Wren 4B", "[jetson] Wren 10B"]
        assert rows[-1][1] == "weights not staged"
        assert rows[kwargs["initial"]][1] == "current"
        return next(selections)

    monkeypatch.setattr(app, "select", choose)
    app.handle("/model")
    assert "Wren 4B" in app.footer_parts()[0]
    app.handle("/model")  # cancel
    assert "Wren 4B" in app.footer_parts()[0]
    popen.assert_not_called()
    worker = prepare(*reply("a" * 128), *reply("b" * 128))
    popen.return_value = worker
    worker.poll.return_value = None
    for _ in range(2):
        app.handle(prefix)
        app.worker.join(5)
        assert not app.busy and not app.worker.is_alive()
    assert popen.call_count == 1 and popen.call_args.args[0][-1] == "wren-206"
    assert [json.loads(c.args[0])["prompt"] for c in worker.stdin.write.call_args_list] == [prefix, prefix]
    app.handle("/model")
    worker.stdin.close.assert_called_once()
    assert "Wren 10B" in app.footer_parts()[0]
    app.handle("do not send to another model")
    assert popen.call_count == 1 and worker.stdin.write.call_count == 2
    app.handle("/model back")
    assert app.footer_parts()[0] == old_model and app.wren is None
    assert agent.items == transcript and session.read_settings() == defaults


@pytest.mark.parametrize("model", ["10b", "Wren 10B", "wren-10b"])
def test_10b_never_sends_a_prefix_to_4b(tmp_path, launch, model):
    app = terminal(tmp_path, ["wren-4b", "wren-10b"])
    prepare, popen = launch
    worker = prepare(ready=READY)
    popen.return_value = worker
    app.command("/model " + model)
    assert app.wren.model == "wren-10b"
    assert app.send_wren("Private prefix") is False
    assert popen.call_args.args[0][-1] == "wren-220"
    worker.stdin.write.assert_not_called()
    assert app.wren.worker is None


def test_10b_correct_identity_receipt_and_switch_back(tmp_path, launch, capsys):
    app = terminal(tmp_path, ["wren-4b", "wren-10b"])
    prepare, popen = launch
    worker = prepare(*reply("byte" * 32), ready=dict(READY, model="wren-220"))
    popen.return_value = worker
    app.command("/model 10b")
    assert app.send_wren("Seed")
    assert "254.0 tok/s" in capsys.readouterr().out
    app.command("/model astra")
    worker.stdin.close.assert_called_once()
    assert app.wren is None and "Astra" in app.footer_parts()[0]


def test_jetson_pauses_wakes_and_does_not_accept_agent_chat(tmp_path, launch):
    app = terminal(tmp_path, ["wren-4b"])
    app.command("/model 4b")
    assert app._on_wake({"source": "monitor", "text": "notice"}) == "queued"
    assert not app._wake_ready()
    with pytest.raises(RuntimeError, match="Jetson"):
        app._on_chat(None, "note")
    app.command("/model back")
    assert app._wake_ready()
    launch[1].assert_not_called()


def test_jetson_discovery_menu_and_interruption(tmp_path, launch, monkeypatch):
    from freehand import session, ui

    session.save_setting("wren_jetson", ["wren-4b"])
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)
    monkeypatch.setattr(app, "models", lambda: [app.agent.cfg["model"]])
    monkeypatch.setattr(app, "select", lambda title, rows, **kw: next(
        i for i, row in enumerate(rows) if row[0] == "[jetson] Wren 4B"))
    app.command("/model")
    assert app.wren.model == "wren-4b"
    app.busy = True
    app.wren.worker = launch[0]()
    app.wren.worker.poll.return_value = None
    app.interrupt()
    app.wren.worker.terminate.assert_called_once()
    app.close_wren()
    assert app.wren is None
