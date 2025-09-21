import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'        # OpenMP
os.environ['OPENBLAS_NUM_THREADS'] = '1'   # numpy/scipy --- OpenBLAS
os.environ['MKL_NUM_THREADS'] = '1'        # MKL（numpy、scipy、pytorch）
os.environ['NUMEXPR_NUM_THREADS'] = '1'    # numexpr
os.environ['JOBLIB_MULTIPROCESSING'] = '1' # joblib/scikit-learn

from main_eval_function import get_set_level_metrics

task_id = sys.argv[1]  # XXX: not used currently, but reserved for future use, so you can pass any string
infer_dir = sys.argv[2]
institution_filter = sys.argv[3] if len(sys.argv) > 3 else ''

if len(institution_filter) == 0:
    institution_filter = None

get_set_level_metrics(
    task_id=task_id,
    infer_dir=infer_dir,
    institution_filter=institution_filter,
    )
