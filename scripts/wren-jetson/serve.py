"""One private Slurm stdio session. No network listeners, tools or prompt logs."""
import time
started = time.monotonic()

import json
import os
from pathlib import Path
import sys
import warnings

import torch
import paged

MODELS = Path(__file__).resolve().parent.parent / 'models'
DIGEST = '98ec802f2c1869f4c4f67c697aefe0259de73eee82f56f77253a039418dfda21'
# This particular CUDA build warns even though Orin BF16 matmul and CED graph
# replay pass. Report the caveat briefly rather than obscuring the prompt.
warnings.filterwarnings('ignore', message=r'Found GPU0 Orin which is of compute capability',
                        category=UserWarning, module=r'torch.cuda')


def send(kind, **fields):
    print(json.dumps(dict(type=kind, **fields), allow_nan=False), flush=True)


def valid(request):
    if type(request) is not dict or not isinstance(request.get('prompt'), str):
        return False
    n = request.get('limit')
    t = request.get('temperature')
    seed = request.get('seed')
    return (1 <= len(request['prompt'].encode('utf-8')) <= 4096 and type(n) is int and 1 <= n <= 2048
            and type(t) in (int, float) and 0 <= t <= 2 and type(seed) is int and 0 <= seed < 2**32)


@torch.inference_mode()
def complete(model, reader, request):
    prompt = request['prompt'].encode('utf-8')
    temperature = request['temperature']
    rng = torch.Generator(device='cuda').manual_seed(request['seed'])
    # Keep graph allocations warm. Reset all prefix state and logical weight
    # hits between trials, so no prompt conditions the next one.
    reader.reset()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    scores, state = paged.seed(model, prompt[0])
    for byte in prompt[1:]:
        scores, state = paged.step(model, state, byte)
    for i in range(request['limit']):
        if temperature:
            probs = torch.softmax((scores[0]-scores[0].max())/temperature, dim=-1)
            byte = int(torch.multinomial(probs, 1, generator=rng).item())
        else:
            byte = int(torch.argmax(scores[0]).item())
        # .item() synchronises the selected output with the host on every byte.
        now = time.monotonic()
        if not i:
            first = now
        send('byte', value=byte)
        if i+1 < request['limit']:
            scores, state = paged.step(model, state, byte)
    if not torch.isfinite(scores).all().item():
        raise RuntimeError('Nonfinite Wren scores')
    send('done', tokens=i+1, ttft_s=first-start, decode_s=now-first,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,
         expert_mib=reader.misses*reader.expert_bytes/2**20, patches=state['patches'])


def checkpoint(name):
    # A new size is a distinct run, not a second alias for the 4B checkpoint.
    if name == 'wren-206':
        return MODELS / '206', '20261201-234729-178f', DIGEST, 195504
    if name != 'wren-220':
        raise ValueError('Unknown Wren model')
    root = MODELS / '220'
    info = json.loads((root/'receipt.json').read_bytes())
    if (info.get('run') != '20261209-020412-0763' or info.get('numel') != 9916762930
            or info.get('dtype') != 'bf16' or not isinstance(info.get('step'), int) or info['step'] < 1):
        raise ValueError('Expected the trained Wren 10B #220 BF16 export')
    return root, info['run'], info['sha256'], info['step']


def main():
    if os.environ.get('SLURM_JOB_PARTITION') != 'jetson' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Requires the Jetson Slurm partition')
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA device; no CPU fallback')
    name = sys.argv[1] if len(sys.argv) > 1 else 'wren-206'
    root, run, digest, step = checkpoint(name)
    config = json.loads((root/'config.json').read_bytes())
    if config.get('run_id') != run:
        raise ValueError('Configuration and Wren checkpoint disagree')
    with (root/'weights.npz').open('rb', buffering=0) as f, torch.inference_mode():
        model, reader, depth, meta = paged.load(f, digest, config['compiled']['cfg'])
        if meta['step'] != step or (name == 'wren-206' and depth != dict(core_passes=5, local_passes=11)):
            raise ValueError('Unexpected checkpoint or pass schedule')
        torch.cuda.synchronize()
        send('ready', version=1, model=name, job=os.environ['SLURM_JOB_ID'], load_s=time.monotonic()-started)
        for line in sys.stdin:
            req = json.loads(line)
            if not valid(req):
                raise ValueError('Invalid sampling parameters')
            complete(model, reader, req)


if __name__ == '__main__':
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
