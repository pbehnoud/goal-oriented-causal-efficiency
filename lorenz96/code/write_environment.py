"""Record the actual runtime, versions, and resource quota for a fresh rerun."""
import json, platform, sys
from pathlib import Path
from paths import WORK_ROOT, CACHE_ROOT, ensure_workdirs, input_path, add_source_argument, peak_rss_mib
import numpy, scipy, numba, matplotlib
from l96_engine import DEFAULT_THREADS
ROOT = WORK_ROOT
def main():
    ensure_workdirs()
    cpu = platform.processor()
    p = Path('/proc/cpuinfo')
    if p.exists():
        cpu = next((line.split(':', 1)[1].strip() for line in p.read_text().splitlines()
                    if line.startswith('model name')), cpu)
    quota = Path('/sys/fs/cgroup/cpu.max')
    data = dict(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                numba=numba.__version__, matplotlib=matplotlib.__version__,
                platform=platform.platform(), cpu=cpu,
                cpu_quota=quota.read_text().strip() if quota.exists() else 'unavailable',
                numba_threads=DEFAULT_THREADS, blas_threads=1,
                note='Actual rerun environment; measured times depend on this machine and load.')
    (ROOT/'checks').mkdir(exist_ok=True, parents=True)
    (ROOT/'checks'/'environment.json').write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2))

if __name__=="__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
