"""Sample the Linux worker tree. Keep the command and its output visible."""
import json
import shutil
import os
import subprocess
import sys
from pathlib import Path
from time import sleep,monotonic


def tree_kib(pid):
    proc = Path('/proc')/str(pid)
    try:
        status = (proc/'status').read_text()
        children = (proc/'task'/str(pid)/'children').read_text().split()
    except (FileNotFoundError,ProcessLookupError):
        return 0
    return sum(int(row.split()[1]) for row in status.splitlines() if row.startswith('VmRSS:')) + sum(
        tree_kib(p) for p in children)


def monitor(log,command,*,max_tree_kib=2**60,max_wall_s=float("inf")):
    tick = monotonic()
    peak = 0
    with log.open('w') as f, subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT) as p:
        pos = 0
        pressure = 0
        while p.poll() is None:
            peak = max(peak,tree_kib(p.pid))
            with log.open() as stream:
                stream.seek(pos)
                print(stream.read(),end='',flush=True)
                pos = stream.tell()
            available = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
            pressure = pressure+1 if available < int(os.getenv('AB_MIN_KIB','1150000')) else 0
            if (pressure>20 or peak>max_tree_kib or monotonic()-tick>=max_wall_s
                    or shutil.disk_usage('.').free < int(os.getenv('AB_FLOOR_BYTES','25000000000'))):
                print('Stopping for elapsed time, memory or disk reserve',flush=True)
                p.terminate()
            sleep(.25)
        print(log.read_text()[pos:],end='',flush=True)
        stats = dict(wall_s=monotonic()-tick,process_tree_peak_KiB=peak,exit_code=p.returncode)
        log.with_suffix('.json').write_text(json.dumps(stats))
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode,command)


if __name__=='__main__':
    monitor(Path(sys.argv[1]),[sys.executable,'-u','-m','physgraph.foundation.run',*sys.argv[2:]])
