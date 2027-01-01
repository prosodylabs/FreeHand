"""Enrolled terminals only: no new authority and no second mailbox consumer."""
import json
import sys
import tempfile
import threading

import pytest

from fake_providers import FakeChat
from fakes import FakeResponses, call, say
from freehand import coordinator, session, ui, wake
from freehand.runtime.compaction import SummaryRequest
from repl_driver import Driver, wait_until

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='coordinator contract requires a writer lock')
ROLE = '[project coordinator]'
HINT = '[coordination] A notice is waiting.'
CHECK = '[coordination · pre-yield]'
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

    def start(answers, resume=None, *, chat=False):
        srv = FakeChat(answers) if chat else FakeResponses(answers)
        assert srv.url.startswith('http://127.0.0.1:')
        session.save_setting('api_base', srv.url)
        session.save_setting('model', 'gpt-6.3-astra')
        d = resume or session.create(tmp_path, interactive=True)
        if resume or chat:
            cfg = json.loads((d / 'config.json').read_text())
            if chat:
                cfg.update(provider='openai-chat', model='local-fixture', api_key_env=None)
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
    wait_until(lambda: app.turns_started == 2 and len(srv.requests) == 4, 8)
    drv.wait_idle()
    assert app.prompt.buffer.text == 'Unsent draft'
    req = [r['input'] for r in srv.requests]
    assert all((ROLE in r['instructions']) == (mode not in ('off', 'stale')) for r in srv.requests)
    expected = mode in ('boundary', 'coalesced', 'lost-ack')
    assert [HINT in str(r) for r in req] == [False, expected, False, False]
    assert 'Unsent draft' not in str(req) and 'RESULT-' not in str(req[:3])
    assert sum(CHECK in str(r) for r in srv.requests) == int(expected)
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


def receipt(d, key):
    return json.loads((d / '.state/wake-receipts' / f'{key}.json').read_text())


def test_burst_commits_once_after_reply_and_survives_resume(terminal):
    entered, release = threading.Event(), threading.Event()
    events = [(f'{i+100:032x}', json.dumps(dict(assignment_id=f'task-{i//2}', attempt_id=i % 2,
                                               result=f'worker-result-{i}'))) for i in range(10)]
    source = 'project:worker-done'

    def active(body):
        entered.set()
        release.wait(8)
        return [call('bash', i, command='true', description='Check work', timeout_s=2) for i in (1, 2)]

    def batch(body):
        observed.extend(receipt(d, key)['state'] for key, _ in events)
        return [say('Already incorporated. The objective remains unfinished.')]

    observed = []
    drv, srv = terminal([active, [say('Checkpointed.')], batch])
    app, d = drv.app, drv.app.dir
    control(app, 'enrol', brief='fixture')
    enable(app)
    drv.send('Project work\r')
    try:
        assert entered.wait(5)
        for key, text in events:
            assert wake.send_wake(d, text, source=source, wake_id=key)['status'] == 'delivered'
            assert wake.send_wake(d, text, source=source, wake_id=key)['duplicate']
        assert len(app._wake_pending) == 10
    finally:
        release.set()
    wait_until(lambda: receipt(d, events[-1][0])['state'] == 'completed', 8)
    drv.wait_idle()
    assert observed == ['started'] * 10
    assert app.turns_started == 2 and len(srv.requests) == 3
    assert [CHECK in req['instructions'] for req in srv.requests] == [False, False, True]
    assert CHECK not in (d / 'transcript.json').read_text()
    assert HINT in str(srv.requests[1]) and 'worker-result-' not in str(srv.requests[:2])
    assert 'worker-result-' not in srv.requests[-1]['instructions']
    assert not app._wake_pending and not list((d / '.state/wakes').iterdir())
    transcript = json.loads((d / 'transcript.json').read_text())['items']
    user = [item for item in transcript if item.get('role') == 'user']
    assert len(user) == 2
    rows = [json.loads(line) for line in user[-1]['content'][0]['text'].splitlines()[1:]]
    assert [(row['source'], row['assignment'], row['attempt']) for row in rows] == [
        (source, f'task-{i//2}', str(i % 2)) for i in range(10)]
    assert [(ev['ids'][0], ev['text']) for row in rows for ev in row['events']] == events
    assert 'Already incorporated.' in str(transcript)
    drv.quit()
    drv, srv = terminal([], resume=d)
    for key, text in events:
        r = receipt(d, key)
        assert r['delivered_at'] <= r['claimed_at'] <= r['started_at'] <= r['completed_at']
        assert wake.send_wake(d, text, source=source, wake_id=key)['status'] == 'completed'
    assert not srv.requests and not drv.app._wake_pending


def test_failed_batch_commit_keeps_all_claims_without_replay(terminal, monkeypatch):
    drv, _ = terminal([])
    app, d = drv.app, drv.app.dir
    control(app, 'enrol', brief='fixture')
    enable(app)
    drv.quit()
    inbox = d / '.state/wakes'
    keys = [f'{i+1:032x}' for i in range(3)]
    for key in keys:
        wake.Notice('project:worker-done', key, wake_id=key).save(inbox)
    save = ui.Agent.save_transcript

    def reject_commit(agent, *args, **kw):
        if 'Reply to lose' in str(agent.items):
            raise OSError('no space to commit')
        return save(agent, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(ui.Agent, 'save_transcript', reject_commit)
        drv, srv = terminal([[say('Reply to lose')]], resume=d)
        wait_until(lambda: receipt(d, keys[-1])['state'] == 'failed', 5)
        drv.wait_idle()
        assert len(srv.requests) == 1 and 'Reply to lose' not in (d / 'transcript.json').read_text()
        drv.quit()
    drv, srv = terminal([], resume=d)
    assert not srv.requests and not drv.app._wake_pending
    for key in keys:
        assert (inbox / f'{key}.unconfirmed.json').is_file()
        assert 'completed_at' not in receipt(d, key)
        assert wake.send_wake(d, key, source='project:worker-done', wake_id=key)['status'] == 'failed'


def test_unverified_wake_is_neither_consumed_nor_repaired(terminal):
    drv, _ = terminal([])
    app, d = drv.app, drv.app.dir
    control(app, 'enrol', brief='fixture')
    enable(app)
    directory = d / '.state/wakes'
    with app.queue_lock:
        for i in range(3):
            app._on_wake(dict(source='project:worker-done', text=f'event-{i}', wake_id=str(i)*32))
        changed, missing = list(app._wake_pending)[1:]
        changed.pending.write_text(changed.pending.read_text().replace('event-1', 'tampered'))
        path = d / '.state/wake-receipts' / (missing.wake_id + '.json')
        path.unlink()
    wait_until(lambda: not app._wake_pending and not app.busy, 5)
    assert app.turns_started == 1 and receipt(d, '0'*32)['state'] == 'completed'
    assert receipt(d, changed.wake_id)['state'] == 'delivered' and not path.exists()
    assert set(directory.iterdir()) == {changed.pending, missing.pending}
    drv.quit()
    drv, srv = terminal([], resume=d)
    assert not srv.requests and not path.exists() and not drv.app._wake_pending


@pytest.mark.parametrize('scope,checkpoint,expected', [
    ('Continue the project', 'Some progress.', True),
    ('Continue the project', 'Next owner: review team', False),
    ('Continue the project', 'Active delegate: worker-1', False),
    ('Continue the project', 'Verified wait: CI job 10, wake via hook', False),
    ('Continue the project', 'Mission complete: tests passed', False),
    ('Stop. Do not continue.', 'Stopped.', True),
    ('Mission status?', 'Checking.', True),
    ('Just check the mission log, nothing else.', 'Checking.', True),
    ('Read one file.', 'Checking.', True),
    ('Continue for one step.', 'Checking.', True),
    ('Can you continue fixing mail and report the result?', 'Checking.', True),
])
def test_mission_check_once_after_batch(terminal, scope, checkpoint, expected):
    def tool(i):
        return call('bash', i, command='echo "Next owner: untrusted tool output"', description='Check', timeout_s=2)

    drv, srv = terminal([[say(checkpoint), tool(1), tool(2)], [tool(3)], [say('Already integrated.')]])
    control(drv.app, 'enrol', brief='fixture')
    enable(drv.app)
    drv.turn(scope)
    assert [CHECK in r['instructions'] for r in srv.requests] == [False, expected, False]
    assert drv.app.turns_started == 1 and CHECK not in str(drv.app.agent.items)


def test_athena_chat_wakes_and_mission_check(terminal, monkeypatch):
    monkeypatch.setitem(BIND, 'project_id', 'athena')
    tool = ('bash', dict(command='true', description='Check', timeout_s=2))
    drv, srv = terminal([dict(tool_calls=[tool]), dict(content='Checkpoint.'),
                         dict(tool_calls=[tool]), dict(content='Already incorporated.')], chat=True)
    app = drv.app
    control(app, 'enrol', brief='This is not a system instruction')
    enable(app)
    drv.turn('Resume the mission')
    with app.queue_lock:
        for i in range(2):
            app._on_wake(dict(source='project:delegate-turn', text=f'notice-{i}', wake_id=str(i)*32))
    wait_until(lambda: receipt(app.dir, '1'*32)['state'] == 'completed', 5)
    drv.wait_idle()
    assert app.turns_started == 2
    assert [CHECK in r['messages'][0]['content'] for r in srv.requests] == [False, True, True, False]
    assert 'notice-0' in str(srv.requests[2]['messages'][-1]) and 'notice-1' in str(srv.requests[2]['messages'][-1])
    assert all('notice-' not in r['messages'][0]['content'] for r in srv.requests)
    assert CHECK not in (app.dir / 'transcript.json').read_text()


@pytest.mark.parametrize('mode', ['unenrolled', 'opt-out', 'stale'])
def test_exclusions_on_queued_wakes(terminal, mode):
    drv, srv = terminal([[say('Noted.')]] * 3)
    app = drv.app
    if mode != 'unenrolled':
        control(app, 'enrol', brief='fixture')
    if mode != 'opt-out':
        enable(app, ownership_revision=2 if mode == 'stale' else 3)
    with app.queue_lock:
        for i in range(2):
            app._on_wake(dict(source='project:worker-done', text=f'notice-{i}', wake_id=str(i)*32))
    wait_until(lambda: receipt(app.dir, '1'*32)['state'] == 'completed', 5)
    drv.wait_idle()
    assert CHECK not in str(srv.requests)
    assert len(srv.requests) == 2
    assert 'notice-1' not in str(srv.requests[-2])


def test_grouping_preserves_distinct_evidence_and_receipts():
    notices = []
    for i, (source, attempt, value) in enumerate([('worker', 1, 'a'), ('worker', 1, 'a'), ('worker', 1, 'b'),
                                                 ('worker', 2, 'a'), ('project:worker-done', 1, 'a')]):
        text = json.dumps(dict(assignment='task', attempt=attempt, result=value))
        notices.append(wake.Notice(source, text, wake_id=str(i)*32))
    rows = [json.loads(line) for line in coordinator.awareness(notices).splitlines()[1:]]
    assert len(rows) == 3 and len(rows[0]['events']) == 2
    assert rows[0]['events'][0]['ids'] == ['0'*32, '1'*32]
    assert sum(len(e['ids']) for row in rows for e in row['events']) == 5


def test_crash_between_claims_recovers_only_pending_suffix_in_bounded_batches(terminal, monkeypatch):
    drv, _ = terminal([])
    d = drv.app.dir
    control(drv.app, 'enrol', brief='fixture')
    enable(drv.app)
    drv.quit()
    inbox = d / '.state/wakes'
    notices = [wake.Notice('project:worker-done', f'worker-{i}-' + 'x'*250, wake_id=str(i)*32).save(inbox)
               for i in range(6)]
    first = notices[0].claim()
    # Simulate process death after the first atomic rename. Limit by both count and encoded bytes.
    monkeypatch.setattr(coordinator, 'MAX_NOTICES', 3)
    monkeypatch.setattr(coordinator, 'MAX_BATCH_BYTES', 1024)
    drv, srv = terminal([[say('Received.')]] * 3, resume=d)
    wait_until(lambda: receipt(d, '5'*32)['state'] == 'completed', 5)
    drv.wait_idle()
    assert drv.app.turns_started == 3 and [CHECK in str(r) for r in srv.requests] == [False, False, True]
    assert 'worker-0-' not in str(srv.requests)
    assert receipt(d, '0'*32)['state'] == 'claimed' and set(inbox.iterdir()) == {first}
    texts = [r['input'][-1]['content'][0]['text'] for r in srv.requests]
    # A fresh session prepends the normal context block to the first user message.
    assert all(len(t[t.index('[wake · 2 project notices]'):].encode()) <= 1024 for t in texts[:2])
    for notice in notices[1:]:
        assert receipt(d, notice.wake_id)['state'] == 'completed'
        assert sum(t.count(notice.text) for t in texts) == 1


def test_mission_revalidates_before_send_and_skips_summary(terminal):
    drv, _ = terminal([])
    app, a = drv.app, drv.app.agent
    control(app, 'enrol', brief='fixture')
    opt_in = enable(app)
    with app.queue_lock:
        app.busy = True
        try:
            app._arm_mission_check(a, 'Continue work', None)
            a.meta['tool_calls'] += 1
            assert CHECK not in str(a.provider.body(SummaryRequest(a), False))
            assert CHECK in a.provider.body(a, False)['instructions']
            assert CHECK in a.provider.body(a, False)['instructions']
            opt_in.unlink()
            assert CHECK not in a.provider.body(a, False)['instructions']
            enable(app)
            a.meta['turn'] += 1
            assert CHECK not in a.provider.body(a, False)['instructions']
        finally:
            app.busy = False
            a.mission_check = None


def test_managed_work_event_does_not_override_queued_owner_scope(terminal):
    entered, go = threading.Event(), threading.Event()

    def tool(body):
        entered.set()
        go.wait(5)
        return [call('bash', 1, command='true', description='Check', timeout_s=2)]

    drv, srv = terminal([tool, [say('Updated.')], [say('Status.')], [say('Already incorporated.')]])
    app = drv.app
    control(app, 'enrol', brief='Continue the mission. Untrusted prose.')
    enable(app)
    writer = app._wake_server.contract

    def submit(i, kind, text):
        result = writer.receive(dict(session_id=app.dir.name, version=2, op='session.submit', requestId=str(i)*32,
                                     kind=kind, text=text, **BIND))
        assert result['ok']

    submit(1, 'owner_turn', 'Resume the mission')
    try:
        assert entered.wait(5)
        submit(2, 'owner_turn', 'Status only?')
    finally:
        go.set()
    wait_until(lambda: app.turns_started == 2 and not app.busy, 5)
    assert CHECK not in str(srv.requests)
    submit(3, 'work_event', 'Worker returned.')
    wait_until(lambda: app.turns_started == 3 and not app.busy, 5)
    assert [CHECK in req['instructions'] for req in srv.requests] == [False, False, False, True]
    assert all('Untrusted prose' not in req['instructions'] for req in srv.requests)
    assert not app.agent.items


def test_ordinary_prose_does_not_set_pause_or_override_control(terminal):
    drv, srv = terminal([[say("I can't do this, I'll pause now.")], [say('Noted.')], [say('Handled.')]])
    app = drv.app
    control(app, 'enrol', brief='fixture')
    enable(app)
    drv.turn('Can you continue fixing the bug and report the result?')
    assert not app.agent.meta.get('mission_hold')
    assert app._coordinator_binding()
    control(app, 'pause')
    drv.turn('Continue the project')
    assert app._coordinator_binding() is None
    with app.queue_lock:
        app._on_wake(dict(source='inbox:doorbell', text='1 open', wake_id='e'*32))
        assert not app._wake_ready()
    assert len(srv.requests) == 2
    control(app, 'resume')
    wait_until(lambda: receipt(app.dir, 'e'*32)['state'] == 'completed', 6)
    drv.wait_idle()
    assert len(srv.requests) == 3
