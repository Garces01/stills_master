"""
run_pipeline.py - steps 1-5 for every observation in config.yaml, then the master table.

Usage (from the RFI_pipeline folder, environment SKAMPIDATA):

    python run_pipeline.py                         # all observations of config.yaml, then the master
    python run_pipeline.py --obs EDD_2023-08-07T15_07_54     # one observation (master rebuilt after)
    python run_pipeline.py --obs EDD_2023-08-07T15_07_54 --scans scan/000/P0_ND0
    python run_pipeline.py --master-only           # only rebuild results/master/ from existing tables
    python run_pipeline.py --config my_test.yaml   # another settings file (e.g. to test a change)

Each observation takes about 40 min (4 scans).  Long runs survive a closed
terminal with:  nohup python run_pipeline.py > run.log 2>&1 &
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rfi.config import load_config          # noqa: E402
from rfi.pipeline import build_master, run_observation   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='settings file (default: config.yaml next to this script)')
    ap.add_argument('--obs', nargs='*', default=None, help='observations to run (default: all in the config)')
    ap.add_argument('--scans', nargs='*', default=None, help="scans to run, e.g. scan/000/P0_ND0 (default: all selected)")
    ap.add_argument('--jobs', type=int, default=None, help='parallel processes (default: compute.n_jobs)')
    ap.add_argument('--master-only', action='store_true', help='only rebuild the master table')
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.jobs:
        cfg = cfg.set(n_jobs=a.jobs)
    if not a.master_only:
        for obs in a.obs or cfg.observations:
            if obs not in cfg.observations:
                sys.exit(f'{obs} is not in data.observations of the config')
            t0 = time.time()
            run_observation(obs, cfg, a.scans)
            print(f'{obs}: done in {(time.time() - t0) / 60:.1f} min', flush=True)
    m = build_master(cfg)
    print(f'master: {len(m)} peaks -> results/master/metrics_per_peak_master.csv')


if __name__ == '__main__':
    main()
