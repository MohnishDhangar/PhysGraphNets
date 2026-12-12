"""One simulation attempt, same entry point locally and on notebook workers."""
import argparse
from pathlib import Path
from time import perf_counter

from .records import resources, require
from .trajectory import MESHES
from .selective import resolve, CONTROL_MESHES
from .recovery import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',choices=MESHES|CONTROL_MESHES)
    parser.add_argument('mesh',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('--spec',default='configs/teacher/ellipse-lift.json')
    parser.add_argument('--prior',type=Path,action='append',default=[])
    parser.add_argument('--until',type=int,default=6400)
    parser.add_argument('--seconds',type=float,default=3600)
    parser.add_argument('--reserve-gb',type=float,default=25.)
    args = parser.parse_args()
    env = resources()
    require(env['disk_free_bytes']>(args.reserve_gb+.6)*1e9,'disk reserve')
    require(env['memory_KiB']['MemAvailable']> (2300000 if '-' in args.job else 1200000),'RAM reserve')
    if args.job in CONTROL_MESHES:
        require(env['memory_KiB']['MemAvailable']>=2.7*1024**2, 'control RAM reserve')
    tick = perf_counter()
    d = resolve(args.job,args.mesh,args.spec)
    print(execute(d,args.job,args.root,prior=args.prior,until=args.until,seconds=args.seconds,
                  setup=perf_counter()-tick),flush=True)


if __name__=='__main__':
    main()
