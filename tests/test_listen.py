"""Audio is opt-in and never triggers a normal session or a second API request."""
import base64
import io
import json
import urllib.error
import wave

import pytest

from freehand import cli, listen
from freehand.runtime import auth, providers, subscriptions


def recording(path, value=7, width=2):
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, width, 16000, 0, 'NONE', 'NONE'))
        out.writeframes(bytes([value]) * 320)
    return path


@pytest.fixture
def requests(monkeypatch):
    seen = []
    monkeypatch.setattr(auth.Store, 'access_token', lambda *a: pytest.fail('must not use the subscription'))
    monkeypatch.setattr(providers, 'api_key', lambda name: name)

    def send(opener, request, timeout):
        seen.append(request)
        if 'openrouter' in request.full_url:
            return io.BytesIO(b'{"choices":[{"message":{"content":"second"},"finish_reason":"stop"}]}')
        return io.BytesIO(b'{"status":"completed","output":[{"type":"message","role":"assistant",'
                          b'"content":[{"type":"output_text","text":"second"}]}]}')

    monkeypatch.setattr(listen.urllib.request.OpenerDirector, 'open', send)
    return seen


@pytest.mark.parametrize('via', ['openai', 'openrouter'])
def test_two_clips_without_session_or_filenames(via, requests, tmp_path, isolated_home, capsys):
    files = [recording(tmp_path / 'sensitive one.wav'), recording(tmp_path / 'two.wav', 42)]
    assert cli.main(['listen', '--via', via, '-q', 'Which is louder?', *map(str, files)]) == 0
    assert capsys.readouterr().out == 'second\n'
    req, = requests
    data = json.loads(req.data)
    assert b'sensitive' not in req.data and not (isolated_home / 'sessions').exists()
    assert 'tools' not in data and 'instructions' not in data
    if via == 'openrouter':
        assert req.full_url == subscriptions.OPENROUTER + '/chat/completions'
        assert req.get_header('Authorization') == 'Bearer OPENROUTER_API_KEY'
        assert data['model'] == 'openai/' + subscriptions.ASTRA
        msg, = data['messages']
        assert msg['content'][0] == {'type': 'text', 'text': 'Which is louder?'}
        clips = [p['input_audio']['data'] for p in msg['content'][1:] if p['input_audio']['format'] == 'wav']
    else:
        assert req.full_url == providers.Responses.api_base + '/responses'
        assert req.get_header('Authorization') == 'Bearer OPENAI_API_KEY'
        assert data['model'] == subscriptions.ASTRA and data['store'] is False
        msg, = data['input']
        assert msg['content'][0] == {'type': 'input_text', 'text': 'Which is louder?'}
        clips = [p['audio_url'].removeprefix('data:audio/wav;base64,') for p in msg['content'][1:]]
    assert msg['role'] == 'user' and [p['type'] for p in msg['content'][1:]] == ['input_audio'] * 2
    assert [base64.b64decode(c, validate=True) for c in clips] == [f.read_bytes() for f in files]


@pytest.mark.parametrize('bad', ['empty', 'truncated', 'not-wav', 'too-big', 'missing', '8-bit'])
def test_validate_all_files_before_sending(bad, requests, tmp_path, monkeypatch):
    a = recording(tmp_path / 'a.wav')
    b = tmp_path / 'b.wav'
    if bad == '8-bit':
        recording(b, width=1)
    elif bad == 'too-big':
        b.write_bytes(a.read_bytes())
        monkeypatch.setattr(listen, 'MAX_BYTES', 2 * a.stat().st_size - 1)
    elif bad != 'missing':
        b.write_bytes({'empty': b'', 'truncated': a.read_bytes()[:-10], 'not-wav': b'text'}[bad])
    assert cli.main(['listen', '--via', 'openai', '-q', 'compare', str(a), str(b)]) == 2
    assert requests == []


def test_requires_route_and_its_key(requests, tmp_path, monkeypatch, capsys):
    argv = ['listen', '-q', 'compare', str(recording(tmp_path / 'a.wav'))]
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert cli.main(['--credits', 'on', *argv, '--via', 'openrouter']) == 2
    monkeypatch.setattr(providers, 'api_key', lambda name: None)
    assert cli.main([*argv, '--via', 'openai']) == 2
    assert 'No API key' in capsys.readouterr().err
    assert requests == []


@pytest.mark.parametrize('failure', ['http', 'json', 'partial'])
def test_no_retry_relay_or_echo_on_rejection(failure, tmp_path, monkeypatch, requests, capsys):
    def reject(opener, req, timeout):
        requests.append(req)
        if failure == 'http':
            raise urllib.error.HTTPError(req.full_url, 429, 'private', {}, None)
        if failure == 'partial':
            return io.BytesIO(b'{"choices":[{"finish_reason":"length","message":{"content":"private"}}]}')
        return io.BytesIO(b'{"error":"private"}')

    monkeypatch.setattr(listen.urllib.request.OpenerDirector, 'open', reject)
    assert cli.main(['listen', '--via', 'openrouter', '-q', 'compare', str(recording(tmp_path / 'x.wav'))]) == 2
    assert len(requests) == 1
    output = capsys.readouterr()
    assert not output.out and 'private' not in output.err
