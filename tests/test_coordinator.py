"""Managed Astra only: no licence to advance work and no second mailbox consumer."""
import json
import sys
import tempfile
import threading

import pytest

from fakes import FakeResponses, call, say
from freehand import session, ui, wake
from freehand.runtime.compaction import SummaryRequest
from repl_driver import Driver, wait_until

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='coordinator contract requires a writer lock')
ROLE = '[project coordinator]'
HINT = '[coordination] A notice is waiting.'
BIND = dict(project_id='sample-team', ownership_revision=3)


def control(app, action, **args):
    writer = app._wake_server.contract
    response = writer.receive(dict(session_id=app.dir.name, version=2, op='session.control', action=action,
                                   **BIND, **args))
    assert response['ok'], str(response)


def enable(app, **override):
    path = app.dir / '.state/coordinator.json'
    data = dict(version=1, session_id=app.dir.name, **BIND)
    path.write_text(json.dumps({**data, **override}))
    path.chmod(0o600)
    return path


@pytest.fixture
def terminal(tmp_path, monkeypatch, request):
    # Keep AF_UNIX paths short even with a verbose pytest temporary directory.
    home = tempfile.TemporaryDirectory()
    request.addfinalizer(home.cleanup)
    monkeypatch.setenv('FREEHAND_HOME', home.name)
    monkeypatch.setenv('FREEHAND_PHONE_CHAT', '1')
    monkeypatch.setattr(session, 'auto_titles', lambda: False)
    monkeypatch.setattr(ui, 'WARM', False)
    monkeypatch.setattr(ui, '_models_seen', {})
    drivers = []

    def start(answers, resume=None):
        srv = FakeResponses(answers)
        assert srv.url.startswith('http://127.0.0.1:')
        session.save_setting('api_base', srv.url)
        session.save_setting('model', 'gpt-6.3-astra')
        d = resume or session.create(tmp_path, interactive=True)
        if resume:
            # The original fixture listener has stopped. Resume the same ledger on a new local endpoint.
            cfg = json.loads((d / 'config.json').read_text())
            (d / 'config.json').write_text(json.dumps(dict(cfg, api_base=srv.url)))
        drv = Driver(d, tmp_path)
        drivers.append((drv, srv))
        wait_until(lambda: drv.app._wake_server is not None)
        return drv, srv

    yield start
    for drv, srv in drivers:
        try:
            if not drv.thread.is_alive():
                continue
            drv.wait_idle()
            if drv.app.prompt.buffer.text:
                drv.send('\x15')
                wait_until(lambda: not drv.app.prompt.buffer.text)
            drv.quit()
        finally:
            srv.close()


def test_role_follows_binding_not_transcript_or_directory(terminal):
    drv, _ = terminal([])
    app = drv.app
    agent = app.agent

    def role():
        body = agent.provider.body(agent, False)
        return ROLE in body['instructions']

    assert not role()
    path = enable(app)
    assert not role()  # Unbound session, even with a valid opt-in.
    control(app, 'enrol', brief='not a system prompt')
    assert role()
    assert 'sample-team/STATE.md' in agent.provider.body(agent, False)['instructions']
    assert 'not a system prompt' not in agent.provider.body(agent, False)['instructions']
    assert ROLE not in str(agent.provider.body(SummaryRequest(agent), False))
    assert ROLE not in agent.prompt
    agent.items = [agent.provider.note('A rolling summary with no mention of the role.')]
    assert role()
    agent.cfg['model'] = 'another-model'
    assert not role()
    agent.cfg['model'] = 'gpt-6.3-astra'
    path.chmod(0o644)
    assert not role()
    for invalid in (dict(session_id='other'), dict(project_id='other'), dict(ownership_revision=2),
                    dict(ownership_revision=True), dict(extra='injected content')):
        enable(app, **invalid)
        assert not role()
    path.write_text('{')
    assert not role()
    enable(app)
    control(app, 'pause')
    assert not role()
    control(app, 'resume')
    assert role()
    control(app, 'advance_binding', new_revision=4)
    assert not role()
    path.unlink()
    assert not role()


@pytest.mark.parametrize('mode', ['off', 'boundary', 'stale', 'untracked', 'coalesced', 'lost-ack'])
def test_pending(terminal, mode):
    keys = [f'{i+8:032x}' for i in range(2 if mode == 'coalesced' else 1)]
    entered, go = threading.Event(), threading.Event()
    seen = []

    def ask(body):
        entered.set()
        go.wait(5)
        return [call('bash', n, command='true', description='Check fixture', timeout_s=2) for n in (1, 2)]

    def examine(body):
        if mode != 'untracked':
            seen.extend(state(key) for key in keys)
        return [call('bash', 3, command='true', description='Save fixture checkpoint', timeout_s=2)]

    def state(key):
        return json.loads((d / '.state/wake-receipts' / f'{key}.json').read_text())['state']

    drv, srv = terminal([ask, examine, [say('Saved next action.')]] + [[say('Checked evidence.')] for _ in keys])
    app, d = drv.app, drv.app.dir
    control(app, 'enrol', brief='fixture')
    if mode != 'off':
        enable(app, ownership_revision=1 if mode == 'stale' else 3)
    drv.send('Project work\r')
    try:
        assert entered.wait(5)
        drv.send('Unsent draft')
        wait_until(lambda: app.prompt.buffer.text == 'Unsent draft', 3)
        for key in keys:
            result = wake.send_wake(d, 'RESULT-' + key, source='project:worker-done',
                                    wake_id=key if mode != 'untracked' else None)
            assert result['status'] == ('queued' if mode == 'untracked' else 'delivered')
        if mode == 'lost-ack':
            again = wake.send_wake(d, 'RESULT-' + keys[0], source='project:worker-done', wake_id=keys[0])
            assert again['status'] == 'delivered' and len(app._wake_pending) == 1
    finally:
        go.set()
    wait_until(lambda: app.turns_started == 1 + len(keys) and len(srv.requests) == 3 + len(keys), 8)
    drv.wait_idle()
    assert app.prompt.buffer.text == 'Unsent draft'
    req = [r['input'] for r in srv.requests]
    assert all((ROLE in r['instructions']) == (mode not in ('off', 'stale')) for r in srv.requests)
    expected = mode in ('boundary', 'coalesced', 'lost-ack')
    assert [HINT in str(r) for r in req] == [False, expected, False] + [False] * len(keys)
    assert 'Unsent draft' not in str(req) and 'RESULT-' not in str(req[:3])
    results = [it['call_id'] for it in req[1] if it.get('type') == 'function_call_output']
    assert results == ['call_bash_1', 'call_bash_2']
    if mode != 'untracked':
        assert seen == ['delivered'] * len(keys)
        assert all(state(key) == 'completed' for key in keys)
    assert not list((d / '.state/wakes').glob('*.json'))
    for key in keys:
        assert str(req[-1]).count('RESULT-' + key) == 1
    assert HINT not in (d / 'transcript.json').read_text()


def test_resume_compact_disable(terminal):
    drv, srv = terminal([[say('Original progress.')]])
    d = drv.app.dir
    control(drv.app, 'enrol', brief='No private context shared')
    drv.turn('Original request')
    assert ROLE not in str(srv.requests)
    drv.quit()
    path = enable(drv.app)
    drv, srv = terminal([[say('Checkpoint only')], [say('New progress')], [say('Disabled')]], resume=d)
    agent = drv.app.agent
    assert 'Original request' in str(agent.items)
    agent.items.append(agent.provider.user([{'type': 'input_text', 'text': 'Follow up'}]))
    agent.save_transcript()
    agent.cfg['compaction'] = {'enabled': True, 'keep_recent_tokens': 0}
    assert agent.compact_context(force=True)
    assert ROLE not in str(srv.requests[0])
    drv.turn('Resume work')
    assert ROLE in srv.requests[1]['instructions'] and 'Checkpoint only' in str(srv.requests[1]['input'])
    path.unlink()
    drv.turn('No opt-in')
    assert ROLE not in str(srv.requests[2])
    assert ROLE not in (d / 'transcript.json').read_text()


def test_receipt_integrity_and_role_not_inherited(terminal):
    drv, _ = terminal([])
    app = drv.app
    control(app, 'enrol', brief='fixture')
    path = enable(app)
    directory = app.dir / '.state/wakes'
    notice = wake.Notice('project:worker-done', 'Private result', wake_id='b' * 32).save(directory)
    receipt = app.dir / '.state/wake-receipts' / ('b' * 32 + '.json')
    assert notice.is_delivered(directory)
    record = json.loads(receipt.read_text())
    for changed in (dict(state='failed'), dict(digest='different'), dict(session_id='other'), dict(wake_id='c' * 32)):
        receipt.write_text(json.dumps({**record, **changed}))
        assert not notice.is_delivered(directory)
    receipt.unlink()
    assert not notice.is_delivered(directory) and not receipt.exists()
    notice.pending.unlink()
    disabled = path.with_suffix('.off')
    path.rename(disabled)
    path.symlink_to(disabled)
    assert not app._coordinator_context([])[0]


@pytest.mark.parametrize('revoke', ['pause', 'unlink', 'advance', 'ledger', 'unchanged'])
def test_recheck_on_transport_fallback(terminal, monkeypatch, revoke):
    from freehand.runtime import providers
    drv, _ = terminal([])
    app = drv.app
    control(app, 'enrol', brief='fixture')
    path = enable(app)
    sent = []
    ledger = app.dir / '.state/session-contract/ledger.sqlite3'

    def refuse(*args):
        sent.append(args[-1])
        if revoke == 'unlink':
            path.unlink()
        elif revoke == 'pause':
            control(app, 'pause')
        elif revoke == 'advance':
            control(app, 'advance_binding', new_revision=4)
            enable(app, ownership_revision=4)
        elif revoke == 'ledger':
            ledger.rename(ledger.with_suffix('.moved'))
        raise OSError('fixture upgrade failed')

    def post(agent, url, headers, body, parser):
        sent.append(body)
        return {'status': 'completed', 'output': []}

    a = app.agent
    monkeypatch.setattr(a.provider, 'steerable', lambda _: True)
    monkeypatch.setattr(a.provider, 'send_ws', refuse)
    monkeypatch.setattr(providers, '_post', post)
    a.provider.send(a, None, 'none')
    assert len(sent) == 2 and ROLE in sent[0]['instructions']
    assert (ROLE in sent[1]['instructions']) == (revoke == 'unchanged')


def test_same_call_retry_and_bad_notice(terminal):
    drv, _ = terminal([])
    app = drv.app
    control(app, 'enrol', brief='fixture')
    enable(app)
    a = app.agent
    directory = app.dir / '.state/wakes'
    notice = wake.Notice('project:worker-done', 'Private result', wake_id='a' * 32).save(directory)
    receipt = app.dir / '.state/wake-receipts' / ('a' * 32 + '.json')
    record = receipt.read_text()
    for bad in ('[' * 1500 + ']' * 1500, '{"state":"failed",' + record[1:], ' ' * 5000 + record):
        receipt.write_text(bad)
        assert not notice.is_delivered(directory)
    receipt.write_text(record)

    def hint():
        return HINT in str(a.provider.body(a, False))

    with app.queue_lock:
        app.busy = True
        app._wake_pending.append(notice)
        try:
            tool = call('bash', 1, command='true', description='Fixture', timeout_s=2)
            out = a.provider.tool_result('call_bash_1', 'ok')
            a.items = [out]
            assert not hint()
            a.items = [tool, out]
            assert hint() and hint()
            a.meta['turn'] += 1
            assert not hint()
        finally:
            app.busy = False
            app._wake_pending.clear()
            notice.pending.unlink()


@pytest.mark.parametrize('revoke', ['pause', 'unlink', 'advance', 'ledger', 'unchanged'])
def test_recheck_before_first_frame(terminal, monkeypatch, revoke):
    from freehand.runtime import providers
    drv, _ = terminal([])
    app = drv.app
    control(app, 'enrol', brief='fixture')
    path = enable(app)
    a = app.agent
    a.items = [call('bash', 1, command='true', description='Fixture', timeout_s=2),
               a.provider.tool_result('call_bash_1', 'ok')]
    notice = wake.Notice('project:worker-done', 'Private result', wake_id='a' * 32).save(app.dir / '.state/wakes')
    sent = []

    class Channel:
        def __init__(self, *args, **kwargs):
            if revoke == 'unlink':
                path.unlink()
            elif revoke == 'pause':
                control(app, 'pause')
            elif revoke == 'advance':
                control(app, 'advance_binding', new_revision=4)
            elif revoke == 'ledger':
                ledger = app.dir / '.state/session-contract/ledger.sqlite3'
                ledger.rename(ledger.with_suffix('.moved'))

        def send_json(self, request):
            sent.append(request)

        def recv_json(self):
            return dict(type='response.completed', response={'status': 'completed', 'output': []})

        def close(self):
            pass

    monkeypatch.setattr(providers._wsclient(), 'WebSocket', Channel)
    monkeypatch.setattr(a.provider, 'steerable', lambda _: True)
    with app.queue_lock:
        app.busy = True
        app._wake_pending.append(notice)
        try:
            a.provider.send(a, None, 'none')
            assert len(sent) == 1 and sent[0]['type'] == 'response.create'
            assert (ROLE in sent[0]['instructions']) == (revoke == 'unchanged')
            assert (HINT in str(sent)) == (revoke == 'unchanged')
            assert 'Private result' not in str(sent) and notice.is_delivered(app.dir / '.state/wakes')
        finally:
            app.busy = False
            app._wake_pending.clear()
            notice.pending.unlink()
