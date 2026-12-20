"""Athena → Slurm → Wren. No agent session, system prompt, tools or provider fallback."""
from __future__ import annotations

import argparse
import codecs
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Callable, TextIO


MAX_PROMPT = 4096
MODELS = {"wren-4b": ("Wren 4B", "wren-206"), "wren-10b": ("Wren 10B", "wren-220")}


def choices(settings: dict) -> dict[str, bool]:
    """Only installations with a Jetson list offer local completions in the terminal."""
    staged = settings.get("wren_jetson")
    return {m: m in staged for m in MODELS} if isinstance(staged, list) else {}


def label(model: str) -> str:
    return f"[jetson] {MODELS[model][0]}"


def match(query: str) -> str | None:
    name = query.lower().strip().replace(" ", "-")
    return next((m for m in MODELS if name in (m, m.removeprefix("wren-"))), None)


def register(sub) -> None:
    parser = sub.add_parser("wren", help="complete raw text on the Jetson from Athena (no agent or API)",
                            description="Wren 4B #206 · Jetson. One native token = one UTF-8 byte. "
                            "Omit PROMPT to keep the model warm for independent prompts; /quit or Ctrl-D exits.")
    parser.add_argument("prompt", nargs="?", metavar="PROMPT", help="text prefix or - for stdin (max 4096 bytes)")
    parser.add_argument("-n", "--max-tokens", type=int, default=128, help="output bytes, 1–2048 (default 128)")
    parser.add_argument("-t", "--temperature", type=float, default=0.0, help="0 for greedy (default), up to 2")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (unsigned 32-bit, default 0)")
    parser.add_argument("--json", dest="wren_json", action="store_true", help="return text and timings as JSON")
    parser.set_defaults(func=run)


def command(model: str = "wren-4b") -> list[str]:
    # Slurm forwards stdin over its allocation. Keep prompt data out of argv, shell expansion,
    # the job record and the remote environment. The remote account has its own SSD-backed home.
    lib = Path.home() / ".local/share/wren-jetson/lib"
    guard = Path(__file__).with_name("wren_guard.py").read_text(encoding="utf-8")
    return ["srun", "--partition=jetson", "--nodelist=turing-n1", "--gres=gpu:orin_nx:1", "--account=research",
            "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=12G", "--immediate=10", "--time=00:15:00",
            "--job-name=freehand-wren", "--export=NONE", "--chdir=/dev/shm",
            "/usr/bin/env", "HOME=/dev/shm", "PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
            "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1", "KAIROS_ROUTER_FP32_KERNEL=0",
            "/opt/wren-eval/.venv/bin/python", "-IBu", "-c", guard, str(lib), MODELS[model][1]]


def event(stream: TextIO, kind: str) -> dict:
    line = stream.readline(2048)
    if not line:
        raise ValueError("Jetson worker stopped. Check `squeue -p jetson` and the allocation time limit.")
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or data.get("type") != kind:
        raise ValueError(f"Invalid Wren response: expected {kind}.")
    return data


def metric(data: dict, name: str) -> float:
    value = data.get(name)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid Wren metric: {name}.")
    return value


def check_prompt(prompt: str) -> None:
    if not 1 <= len(prompt.encode("utf-8")) <= MAX_PROMPT:
        raise ValueError(f"Provide a prefix of 1–{MAX_PROMPT} UTF-8 bytes.")


def handshake(stream: TextIO, model: str) -> dict:
    ready = event(stream, "ready")
    if (ready.get("version") != 1 or ready.get("model") != MODELS[model][1]
            or not str(ready.get("job")).isascii() or not str(ready.get("job")).isdigit()):
        raise ValueError("Unexpected Jetson worker or checkpoint.")
    metric(ready, "load_s")
    return ready


def generate(prompt: str, writer: TextIO, reader: TextIO, ready: dict, emit: Callable[[str], None] | None,
             *, limit: int = 128, temperature: float = 0.0, seed: int = 0) -> dict:
    request = dict(prompt=prompt, limit=limit, temperature=temperature, seed=seed)
    writer.write(json.dumps(request) + "\n")
    writer.flush()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    output = bytearray()
    for i in range(limit):
        value = event(reader, "byte").get("value")
        if type(value) is not int or not 0 <= value <= 255:
            raise ValueError("Invalid byte from Wren.")
        output.append(value)
        if emit is not None:
            text = decoder.decode(bytes([value]), final=i + 1 == limit)
            # Raw base-model output must never be able to drive the terminal.
            emit("".join(c for c in text if c.isprintable() or c in "\n\t"))
    done = event(reader, "done")
    if done.get("tokens") != limit:
        raise ValueError("Wren output count mismatch.")
    ttft, decode = metric(done, "ttft_s"), metric(done, "decode_s")
    peak, reads = metric(done, "peak_mib"), metric(done, "expert_mib")
    # Time is measured on the worker, first emitted byte to last; not wall time
    # waiting in Slurm, verifying weights, processing the prefix or displaying text.
    rate = (limit - 1) / decode if limit > 1 and decode else None
    return dict(model=ready["model"], job=ready["job"], load_s=ready["load_s"],
                text=output.decode("utf-8", "replace"), input_bytes=len(prompt.encode("utf-8")),
                tokens=limit, token_unit="byte", tokens_per_second=rate, ttft_s=ttft,
                decode_s=decode, peak_cuda_mib=peak, expert_read_mib=reads)


def receipt(result: dict) -> str:
    rate = result["tokens_per_second"]
    speed = f"{rate:.1f} tok/s" if rate is not None else "tok/s n/a"
    return (f"{result['tokens']} byte tokens · {speed} · first {result['ttft_s']:.2f}s · "
            f"CUDA peak {result['peak_cuda_mib']:.0f} MiB · expert reads {result['expert_read_mib']:.0f} MiB")


def complete(args: argparse.Namespace, prompt: str, writer: TextIO, reader: TextIO, ready: dict) -> None:
    def display(text: str) -> None:
        print(text, end="", flush=True)

    result = generate(prompt, writer, reader, ready, None if args.wren_json else display,
                      limit=args.max_tokens, temperature=args.temperature, seed=args.seed)
    if args.wren_json:
        print(json.dumps(result), flush=True)
    else:
        if not result["text"].endswith("\n"):
            print(flush=True)
        print(receipt(result), file=sys.stderr)


class Decoder:
    """One lazy allocation per terminal selection. Never send a prefix before checking model identity."""

    def __init__(self, model: str, staged: bool):
        self.model = model
        self.staged = staged
        self.worker: subprocess.Popen | None = None
        self.ready: dict = {}

    @property
    def title(self) -> str:
        return label(self.model)

    def interrupt(self) -> None:
        worker = self.worker
        if worker is not None and worker.poll() is None:
            worker.terminate()

    def close(self) -> None:
        worker, self.worker = self.worker, None
        self.ready = {}
        if worker is not None:
            with worker:
                try:
                    if worker.stdin:
                        worker.stdin.close()
                    worker.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    worker.terminate()

    def complete(self, prompt: str, emit: Callable[[str], None], notice: Callable[[str], None],
                 stopped: Callable[[], bool]) -> dict:
        if not self.staged:
            raise ValueError(f"{self.title} weights are not staged. Choose another model with /model.")
        check_prompt(prompt)
        if self.worker is None or self.worker.poll() is not None:
            self.close()
            notice(f"Loading {self.title}…")
            self.worker = subprocess.Popen(command(self.model), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
            if stopped():
                self.interrupt()
                raise InterruptedError()
            assert self.worker.stdout is not None
            self.ready = handshake(self.worker.stdout, self.model)
            notice(f"Jetson job {self.ready['job']} · loaded in {self.ready['load_s']:.1f}s")
        assert self.worker.stdin and self.worker.stdout
        if stopped():
            raise InterruptedError()
        return generate(prompt, self.worker.stdin, self.worker.stdout, self.ready, emit)


def run(args: argparse.Namespace) -> int:
    args.wren_json = args.wren_json or args.json
    try:
        if any((args.provider, args.api_base, args.api_key_env, args.session_model, args.credits, args.task is not None,
                args.resume is not None, args.cont, args.fork, args.session_effort)):
            raise ValueError("Wren is local text completion; agent session and provider options do not apply.")
        if not (1 <= args.max_tokens <= 2048 and 0 <= args.temperature <= 2 and 0 <= args.seed < 2**32):
            raise ValueError("Use 1–2048 tokens, a temperature of 0–2 and an unsigned 32-bit seed.")
        prompt = args.prompt
        if prompt == "-" or (prompt is None and not sys.stdin.isatty()):
            prompt = sys.stdin.read(MAX_PROMPT + 1)
        if prompt is not None:
            check_prompt(prompt)
        elif args.wren_json:
            raise ValueError("Give a prefix or pipe stdin for --json.")
        print("Wren 4B #206 · Jetson · loading (one token = one byte)…", file=sys.stderr, flush=True)
        with subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8") as worker:
            assert worker.stdout and worker.stdin
            try:
                ready = handshake(worker.stdout, "wren-4b")
                print(f"Job {ready['job']} · loaded in {metric(ready, 'load_s'):.1f}s", file=sys.stderr)
                if prompt is not None:
                    complete(args, prompt, worker.stdin, worker.stdout, ready)
                else:
                    print("Independent text prefixes · /quit or Ctrl-D to release Jetson · 15 min limit",
                          file=sys.stderr)
                    while True:
                        try:
                            line = input("wren> ")
                        except EOFError:
                            break
                        if line.strip() in ("/quit", "/exit"):
                            break
                        if not line:
                            continue
                        try:
                            check_prompt(line)
                        except ValueError as exc:
                            print(exc, file=sys.stderr)
                            continue
                        complete(args, line, worker.stdin, worker.stdout, ready)
                worker.stdin.close()
                if worker.wait(timeout=10):
                    raise ValueError("Wren job exited unsuccessfully.")
            finally:
                if worker.poll() is None:
                    worker.terminate()
        return 0
    except KeyboardInterrupt:
        print("\nWren interrupted.", file=sys.stderr)
        return 130
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"Wren: {exc}", file=sys.stderr)
        return 2
