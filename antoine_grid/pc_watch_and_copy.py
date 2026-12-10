"""Keeps the PC from idle-sleeping while the three R1 runs (run_pc_R1.sh) work, and copies each finished run to the
server (antoine_grid/runs/) so the server notebook includes it and does not run it again.

    python antoine_grid/pc_watch_and_copy.py

Sleep is prevented only while this script runs (Windows SetThreadExecutionState; no setting is changed).
Closing the lid or choosing Sleep still puts the PC to sleep.
"""
import ctypes
import os
import subprocess
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parent / 'runs'
NAMES = [f'full__{m}__hadamard__R1_sphere__antoine_unscaled' for m in ('TransH', 'DistMult', 'RotatE')]
ENV = Path(__file__).resolve().parents[1] / '.server.env'     # THESIS_SERVER=user@host (local, not in git)
SERVER = os.environ.get('THESIS_SERVER') or dict(l.split('=', 1) for l in ENV.read_text().split() if '=' in l)['THESIS_SERVER']
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

copied = set()
while len(copied) < len(NAMES):
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    for name in NAMES:
        if name not in copied and (RUNS / name / 'summary.json').exists():
            rc = subprocess.call(['scp', '-q', '-o', 'BatchMode=yes', '-r', str(RUNS / name), f'{SERVER}:Thesis/antoine_grid/runs/'])
            print(time.strftime('%H:%M'), name, 'copied to the server' if rc == 0 else f'copy FAILED (rc {rc})', flush=True)
            if rc == 0:
                copied.add(name)
    time.sleep(60)
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
print(time.strftime('%H:%M'), 'all PC runs copied; sleep allowed again', flush=True)
