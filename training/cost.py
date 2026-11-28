"""What a training run would have taken on 1998 computers, and on the machine GPT-1 was trained on.

  python3 cost.py runs/v7.log runs/v9.log [BATCH]

Give every run the model grew through (a run resumed from another counts both). Reads the
model shape, the steps and the time from each train.py log, measures how many
letters a batch really computes (padding included) by drawing batches from mix.py as
train.py does, and prints the work of the run and a table for the main README.

The work counts 6 operations per weight per letter (forward and backward) plus the
attention scores; the 1998 rows divide it by each machine's speed. Old CPUs reached
about half their peak on matrix maths, so the last column uses half the peak; ASCI Red
uses its LINPACK rate, which a model this small could not have reached on 9,152 CPUs.
GPT-1 (OpenAI, June 2018) took a month on "a single 8 GPU machine"; its post counts "8 P600
GPU's * 30 days * 12 TFLOPS/GPU * 0.33 utilization = .96 pfs-days" (12 TFLOPS is a Quadro
P6000; the P600 has about 1), so the row uses 8 x 12 TFLOPS and its own 33%.
The batches come from the current mix.py, so measure soon after the run."""
import random
import re
import sys

import mix

# name, peak FLOPS, realistic FLOPS
MACHINES = [
    ('Pentium MMX 233 (x87), the PC Little runs on', 0.233e9, 0.117e9),
    ('Pentium II 450 (x87, no SSE yet)', 0.45e9, 0.225e9),
    ('DEC Alpha 21264, 600 MHz', 1.2e9, 0.6e9),
    ('ASCI Red, fastest supercomputer of 1998', 1.83e12, 1.338e12),
    ("GPT-1's machine, 2018: 8 GPUs of 12 TFLOPS", 96e12, 96e12 * 0.33),
]
YEAR = 365.25 * 86400


def span(seconds):
    if seconds >= 2 * YEAR:
        return '~%d years' % round(seconds / YEAR)
    if seconds >= 2 * 86400:
        return '~%d days' % round(seconds / 86400)
    if seconds >= 2 * 3600:
        return '~%d hours' % round(seconds / 3600)
    return '~%d minutes' % round(seconds / 60)


def letters_per_batch(bs, pools=4, seed=1):
    """letters computed per step, padding included, as train.Batches builds them"""
    rng, total, n = random.Random(seed), 0, 0
    for _ in range(pools):
        L = []
        for _ in range(bs * 64):
            q, a, _ = mix.sample(rng)
            L.append(len(a) if q is None else len(q) + len(a) + 2)
        L.sort()
        for i in range(0, len(L), bs):
            c = L[i:i + bs]
            total += (max(c) - 1) * len(c)       # the model reads x[:, :-1]
            n += 1
    return total / n


def run_work(log, bs):
    """(work, seconds, letters) of one train.py log, with batches drawn at that run's context"""
    text = open(log).read()
    m = re.search(r'model D=(\d+) L=(\d+) .*CTX=(\d+) .* weights (\d+)', text)
    D, L, ctx, N = map(int, m.groups())
    m = re.search(r'saved \S+ steps (\d+) time (\d+)s', text)
    steps, secs = int(m.group(1)), int(m.group(2))
    mix.set_context(ctx)
    per = letters_per_batch(bs)
    T = per / bs
    work = steps * per * (6 * N + 12 * L * T * D)   # weights fwd+bwd, plus QK and AV fwd+bwd
    print('%s: %d weights, context %d, %d steps of %d, %.0f letters a step, %.1fG letters, %.2e operations in %.1f hours' % (
        log, N, ctx, steps, bs, per, steps * per / 1e9, work, secs / 3600))
    return work, secs


def main(logs, bs=256):
    work, secs = map(sum, zip(*[run_work(log, bs) for log in logs]))
    print('all: %.2e operations in %.1f hours: %.1f TFLOPS sustained\n' % (work, secs / 3600, work / secs / 1e12))
    print('| Machine | Speed (peak) | At peak | Realistic |')
    print('|---|---|---|---|')
    for name, peak, real in MACHINES:
        sp = '%.2f TFLOPS' % (peak / 1e12) if peak >= 1e12 else '%.2f GFLOPS' % (peak / 1e9)
        print('| %s | %s | %s | %s |' % (name, sp, span(work / peak), span(work / real)))


if __name__ == '__main__':
    main([a for a in sys.argv[1:] if a.endswith('.log')], int(sys.argv[-1]) if sys.argv[-1].isdigit() else 256)
