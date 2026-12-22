"""The Wren launcher is remote Linux code; the client still imports on any OS."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from freehand.integrations import wren


@pytest.fixture
def guard():
    if sys.platform != 'linux':
        pytest.skip('Remote Linux policy')
    from freehand.integrations import wren_guard
    return wren_guard


def test_command_uses_private_launch_for_both_sizes():
    for name, (_, worker) in wren.MODELS.items():
        cmd = wren.command(name)
        assert '--chdir=/dev/shm' in cmd and 'HOME=/dev/shm' in cmd and '--export=NONE' in cmd
        assert cmd[-1] == worker and cmd[-5:-3] == ['-IBu', '-c']
        assert cmd[-3] == Path(wren.__file__).with_name('wren_guard.py').read_text(encoding='utf-8')
        assert 'serve.py' not in cmd


def test_no_implicit_disk_cache(guard, monkeypatch):
    monkeypatch.setenv('TMPDIR', '/tmp')
    env = guard.environment('/dev/shm/private')
    for key in ('HOME', 'TMPDIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TRITON_CACHE_DIR', 'TORCH_HOME',
                'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'PYTORCH_KERNEL_CACHE_PATH'):
        assert Path(env[key]).is_relative_to('/dev/shm/private')
    assert env['PYTHONDONTWRITEBYTECODE'] == env['CUDA_CACHE_DISABLE'] == '1'
    assert os.environ['TMPDIR'] == '/tmp'


def test_swap_and_write_detection(guard, monkeypatch):
    monkeypatch.setattr(guard, 'counters', lambda: (17, 0, 0))
    guard.check((17, 0, 0))
    for old in ((16, 0, 0), (17, 0, 1), (17, 4096, 4096)):
        with pytest.raises(RuntimeError, match='swap-out'):
            guard.check(old)


def test_job_limit_not_task_default(guard, monkeypatch):
    values = {'cgroup': '0::/slurm/job_77/step_0/user/task_0', 'memory.swap.peak': '0', 'memory.swap.max': '0'}
    monkeypatch.setattr(Path, 'read_text', lambda f: values[f.name])
    guard.swap_guard('77')
    with pytest.raises(ValueError):
        guard.swap_guard('7')
    for key, value in (('memory.swap.max', 'max'), ('memory.swap.max', '1024'), ('memory.swap.peak', '1')):
        with monkeypatch.context() as m:
            m.setitem(values, key, value)
            with pytest.raises((RuntimeError, ValueError)):
                guard.swap_guard('77')


def test_weights_must_be_immutable_regular_files(guard, tmp_path):
    f = tmp_path / 'w'
    f.write_bytes(b'weights')
    f.chmod(0o600)
    with pytest.raises(ValueError):
        guard.read_only(f, weights=True)
    f.chmod(0o400)
    with guard.read_only(f, weights=True) as src:
        assert not src.writable() and src.read() == b'weights'
    link = tmp_path / 'link'
    link.symlink_to(f)
    with pytest.raises(OSError):
        guard.read_only(link, weights=True)


def test_no_disk_fallback(guard, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'jetson')
    monkeypatch.setenv('SLURM_JOB_ID', '51')
    monkeypatch.setattr(guard, 'swap_guard', lambda job: None)
    monkeypatch.setattr(guard.resource, 'setrlimit', lambda *args: None)
    monkeypatch.setattr(guard.os, 'umask', lambda *args: None)
    monkeypatch.setattr(subprocess, 'check_output', lambda cmd: b'ext4\n')
    with pytest.raises(RuntimeError, match='tmpfs'):
        guard.main()


def test_guard_in_separate_process(guard):
    if not os.access('/dev/shm', os.W_OK):
        pytest.skip('Needs a writable RAM filesystem')
    # Never confine pytest itself. Test rejection in another temporary RAM directory only.
    program = '''
import errno
from pathlib import Path
import subprocess, sys
try:
    restrict(sys.argv[1])
except OSError as exc:
    if exc.errno in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM):
        sys.exit(77)
    raise
except RuntimeError as exc:
    if 'ABI' in str(exc) or 'syscall numbers' in str(exc):
        sys.exit(77)
    raise
(Path(sys.argv[1])/'permitted').write_text('ok')
for mode in ('wb', 'ab', 'xb'):
    try:
        with open(Path(sys.argv[2])/'denied', mode):
            raise AssertionError(mode)
    except PermissionError:
        pass
assert subprocess.call([sys.executable, '-IBc', 'import sys;open(sys.argv[1], "wb")',
                        sys.argv[2]+'/child'], stderr=subprocess.DEVNULL) != 0
'''
    with tempfile.TemporaryDirectory(dir='/dev/shm') as a, tempfile.TemporaryDirectory(dir='/dev/shm') as b:
        src = Path(guard.__file__).read_text().partition("if __name__ == '__main__':")[0]
        code = subprocess.call([sys.executable, '-IBc', src + program, a, b])
        if code == 77:
            pytest.skip('No Landlock ABI 3')
        assert code == 0 and (Path(a) / 'permitted').read_text() == 'ok' and not list(Path(b).iterdir())


def test_advice_keeps_boundaries_and_never_means_to_eof(guard, monkeypatch):
    from types import SimpleNamespace as NS
    calls = []
    monkeypatch.setattr(os, 'sysconf', lambda key: 4096)
    monkeypatch.setattr(os, 'posix_fadvise', lambda *a: calls.append(a))
    t = NS(offset=128, shape=(1024, 2), dtype=NS(itemsize=2))
    assert guard.release_pages(9, t) == 0 and not calls
    t.shape = (1024, 8)
    assert guard.release_pages(9, t) == 3 * 4096
    assert calls == [(9, 4096, 12288, os.POSIX_FADV_DONTNEED)]


@pytest.mark.parametrize('result', ['ok', 'enough', 'digest', 'pressure', 'copy'])
def test_cache_reservation_after_digest_before_copy(guard, monkeypatch, result):
    from types import SimpleNamespace as NS
    events = []
    src = NS(fileno=lambda: 47)
    model = NS(spec=dict(layers=3, recurrence=dict(prelude_layers=1, coda_layers=1)))
    members = {f'layers.{n}.mlp.{p}': f'{n}.{p}' for n in range(3) for p in ('up', 'down')}
    members.update({'layers.0.router': 'router', 'local.mlp.up': 'local'})

    def inspect(f, digest, m):
        assert f is src and digest == 'expected' and m is model
        if result == 'digest':
            raise ValueError('bad digest')
        events.append('verified')
        return members, 42

    def load(f, digest, cfg):
        assert paged.inspect_export(f, digest, model) == (members, 42)
        events.append('copy')
        if result == 'copy':
            raise RuntimeError('copy failed')
        return 'net'

    paged = NS(inspect_export=inspect, load=load)
    monkeypatch.setattr(guard, 'release_pages', lambda fd, t: events.append(t) or 4096)
    monkeypatch.setattr(guard, 'free_mib', lambda: 6000 if result == 'enough' or (
        '0.down' in events and result != 'pressure') else 2500)
    if result in ('ok', 'enough'):
        net, metrics = guard.load_paged(paged, src, 'expected', {})
        assert net == 'net' and metrics['ordinary_advised_bytes'] == 8192
        expected = ['0.up', '0.down'] if result == 'ok' else []
        assert events == ['verified', *expected, 'copy', 'router', 'local']
        assert metrics['expert_advised_bytes'] == len(expected) * 4096
    else:
        with pytest.raises((ValueError, RuntimeError)):
            guard.load_paged(paged, src, 'expected', {})
        assert events == {'digest': [], 'pressure': ['verified', '0.up', '0.down', '2.up', '2.down'],
                          'copy': ['verified', '0.up', '0.down', 'copy']}[result]
    assert paged.inspect_export is inspect
