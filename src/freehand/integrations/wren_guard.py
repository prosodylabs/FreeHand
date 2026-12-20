"""Jetson-only entry point, sent as code over Slurm. No prompt, environment or files are bundled."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import stat
import subprocess
import sys
import tempfile
import time


SHM = '/dev/shm'


def restrict(scratch):
    """Deny filesystem writes by the decoder and its subprocesses, except for RAM and GPU I/O."""
    if sys.byteorder != 'little' or platform.machine() not in ('aarch64', 'x86_64'):
        raise RuntimeError('Unknown Landlock syscall numbers')
    lib = C.CDLL(None, use_errno=True)

    def syscall(n, *args):
        result = lib.syscall(n, *args)
        if result < 0:
            err = C.get_errno()
            raise OSError(err, os.strerror(err))
        return result

    # Linux UAPI: create_ruleset, add_rule, restrict_self. ABI 3 also controls truncation.
    create, add, enforce = 444, 445, 446
    if syscall(create, 0, 0, 1) < 3:
        raise RuntimeError('Landlock ABI 3+ required')
    write, truncate = 1 << 1, 1 << 14
    change = write | sum(1 << bit for bit in range(4, 15))
    mask = C.c_uint64(change)
    fd = syscall(create, C.byref(mask), C.sizeof(mask), 0)

    def allow(path, access, expected):
        path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            if not expected(os.fstat(path_fd).st_mode):
                raise RuntimeError('Invalid writable object')
            # Packed landlock_path_beneath_attr: uint64 allowed_access, int32 parent_fd.
            rule = (C.c_uint64 * 2)(access, path_fd)
            syscall(add, fd, 1, C.byref(rule), 0)
        finally:
            os.close(path_fd)

    try:
        allow(scratch, change, stat.S_ISDIR)
        # cuInit names threads using /proc/self/task/<tid>/comm (O_WRONLY | O_TRUNC).
        allow('/proc/self/task', write | truncate, stat.S_ISDIR)
        for pattern in ('null', 'zero', 'random', 'urandom', 'nvgpu/igpu0/*', 'nvhost-*gpu', 'host1x-fence',
                        'dri/card*', 'nvidia*', 'nvmap', 'nvsci*', 'tegra*', 'dri/renderD*', 'nvidia-caps/*'):
            for node in Path('/dev').glob(pattern):
                if stat.S_ISCHR(node.lstat().st_mode):
                    allow(node, write, stat.S_ISCHR)
        if lib.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
            raise RuntimeError('Cannot set no_new_privs')
        syscall(enforce, fd, 0)
    finally:
        os.close(fd)


def environment(scratch):
    env = os.environ.copy()
    for name in ('HOME', 'TMPDIR', 'TEMP', 'TMP', 'XDG_RUNTIME_DIR', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME',
                 'XDG_DATA_HOME', 'XDG_STATE_HOME'):
        env[name] = scratch
    for name in ('CUDA_CACHE_PATH', 'TRITON_CACHE_DIR', 'TRITON_DUMP_DIR', 'TRITON_OVERRIDE_DIR', 'TORCH_HOME',
                 'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'PYTORCH_KERNEL_CACHE_PATH'):
        env[name] = os.path.join(scratch, name.lower())
    env.update(PYTHONDONTWRITEBYTECODE='1', CUDA_CACHE_DISABLE='1', PYTHONNOUSERSITE='1')
    return env


def swap_guard(job):
    # tmpfs can spill. Require Slurm's actual job cgroup, not the unconstrained leaf task.
    path = Path(Path('/proc/self/cgroup').read_text().strip().removeprefix('0::'))
    group, = (p for p in path.parents if p.name == 'job_' + job)
    root = Path('/sys/fs/cgroup') / group.relative_to('/')
    if any(int((root / f).read_text()) != 0 for f in ('memory.swap.max', 'memory.swap.peak')):
        raise RuntimeError('Require a non-swapping Slurm allocation')


def counters():
    vm = dict(row.split() for row in Path('/proc/vmstat').read_text().splitlines())
    io = dict(row.split() for row in Path('/proc/self/io').read_text().splitlines())
    return int(vm['pswpout']), int(io['write_bytes:']), int(io['cancelled_write_bytes:'])


def check(start):
    if counters() != start:
        raise RuntimeError('Host swap-out or worker storage write detected')


def read_only(path, *, weights=False):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NOATIME | os.O_NONBLOCK)
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode) or (weights and mode & 0o222):
            raise ValueError('Expected an immutable model file')
        return os.fdopen(fd, 'rb', buffering=0)
    except BaseException:
        os.close(fd)
        raise


def worker(lib, model, job):
    start = counters()
    if start[1:] != (0, 0):
        raise RuntimeError('Unexpected storage writes during startup')
    restrict(os.getcwd())
    # Both positive and negative probes are confined to RAM, even if policy installation is broken.
    try:
        with tempfile.TemporaryFile(dir=SHM):
            raise RuntimeError('Unconfined Wren worker')
    except PermissionError:
        pass
    with tempfile.TemporaryFile(dir=os.getcwd()) as f:
        f.write(b'ok')
    if model != 'wren-206':
        raise ValueError('No approved 10B export installed')
    sys.path.insert(0, lib)
    import serve
    import paged
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('Requires CUDA')
    send = serve.send

    def checked_send(kind, **data):
        # Do not acknowledge a request after a failed storage check.
        if kind in ('ready', 'done'):
            check(start)
            data['worker_write_bytes'] = 0
        send(kind, **data)

    serve.send = checked_send
    root, run, digest, step = serve.checkpoint(model)
    with read_only(root / 'config.json') as src:
        cfg = json.load(src)
    if cfg.get('run_id') != run or run != '20261201-234729-178f' or step != 195504:
        raise ValueError('Unexpected Wren run')
    cfg = cfg['compiled']['cfg']
    spec = json.dumps(cfg['chunkedByte'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(spec).hexdigest() != '4bdd93f174bc1f2f9334c551ac9138248be900f378a150ad36bbb5d358f5d291':
        raise ValueError('Unexpected Wren configuration')
    with read_only(root / 'weights.npz', weights=True) as src, torch.inference_mode():
        # Keep the installed worker's digest, reader, arithmetic and request protocol.
        net, reader, depth, meta = paged.load(src, digest, cfg)
        if meta['step'] != step or depth != dict(core_passes=5, local_passes=11):
            raise ValueError('Unexpected checkpoint or pass schedule')
        torch.cuda.synchronize()
        serve.send('ready', version=1, model=model, job=job, load_s=time.monotonic()-serve.started, protected=True)
        for line in sys.stdin:
            req = json.loads(line)
            if not serve.valid(req):
                raise ValueError('Invalid sampling parameters')
            check(start)
            serve.complete(net, reader, req)


def main():
    job = os.environ.get('SLURM_JOB_ID', '')
    if os.environ.get('SLURM_JOB_PARTITION') != 'jetson' or not job.isdecimal():
        raise RuntimeError('Requires Jetson Slurm')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    swap_guard(job)
    if subprocess.check_output(['/usr/bin/stat', '-f', '-c', '%T', SHM]).strip() != b'tmpfs':
        raise RuntimeError('No tmpfs, refusing to fall back to disk')
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        scratch = Path.cwd()
        if scratch.parent != Path(SHM) or not scratch.name.startswith('wren-') or scratch.stat().st_mode & 0o077:
            raise RuntimeError('Expected private tmpfs')
        return worker(sys.argv[2], sys.argv[3], job)
    _, lib, model = sys.argv
    # Only this parent can remove the private directory. Run the same source with a clean interpreter.
    with tempfile.TemporaryDirectory(dir=SHM, prefix='wren-') as scratch:
        source = sys.orig_argv[sys.orig_argv.index('-c') + 1]
        cmd = [sys.executable, '-IBu', '-c', source, '--worker', lib, model]
        return subprocess.run(cmd, cwd=scratch, env=environment(scratch)).returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (BrokenPipeError, KeyboardInterrupt):
        sys.exit(1)
