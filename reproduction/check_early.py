"""Reaggregate early published tables. No claim about missing snapshots."""
from pathlib import Path
from statistics import mean
from math import isclose, isfinite
import csv

BASE = Path(__file__).resolve().parents[1]/'docs/fastnsf/results/failure-analysis'


def rows(name):
    with (BASE/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pair(r):
    return r['scene_id'], r['timestamp0'], r['timestamp1']


def main():
    if not __debug__:
        raise RuntimeError('Do not run with -O')
    ref = rows('patience-sweep/summary.csv')
    runs = rows('patience-sweep/per-frame.csv')
    keys = set(map(pair, rows('patience-sweep/manifest.csv')))
    assert len(keys) == 31 and len(runs) == 155
    assert sorted(int(r['patience']) for r in ref) == [5,10,20,30,50]
    for summary in ref:
        group = [r for r in runs if r['patience'] == summary['patience']]
        assert len(group) == 31 and set(map(pair, group)) == keys
        epe = sum(int(r['epe_points'])*float(r['epe_m']) for r in group)
        epe /= sum(int(r['epe_points']) for r in group)
        for name, value in [('epe_m', epe), ('mean_optimization_s', mean(float(r['optimization_s']) for r in group)),
                            ('fd_m', mean(float(r['fd_m']) for r in group))]:
            assert isclose(value, float(summary[name]), abs_tol=1e-7), (name, value, summary[name])
    vehicles = rows('vehicle-patience-replay/vehicles.csv')
    assert len(vehicles) == 14
    for vehicle in ('81','52'):
        group = [r for r in vehicles if r['vehicle'] == vehicle]
        assert sorted(int(r['patience']) for r in group) == [5,10,20,30,50,60,70]
        assert len({r['snapshot_sha256'] for r in group}) == len(set(map(pair, group))) == 1
        assert all(0 < int(r['export_step']) <= int(r['forward_steps']) and
                   isfinite(float(r['vehicle_epe_m'])) for r in group)
    print('PASS: 155 early rows reaggregated, 14 vehicle record identities checked.')


if __name__ == '__main__':
    main()
