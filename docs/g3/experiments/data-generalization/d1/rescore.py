from pathlib import Path
import sys
import numpy as np
if not hasattr(np, 'NaN'):
    np.NaN = np.nan  # Old OpenSceneFlow spelling, scoped to this process.
s=Path('repo/experiments/g3-heldout-av2-20261216/score.py').read_text()
s=s.replace('("A_CG", "B500_CG", "G3")','("G3","D1-42069","D1-42070","D1-42071")').replace('len(runs)==90 and len(index)==180','len(runs)==120 and len(index)==240')
sys.argv=['score.py','.','.']
exec(compile(s,'score.py','exec'))
