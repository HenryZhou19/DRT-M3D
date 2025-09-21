import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'        # OpenMP
os.environ['OPENBLAS_NUM_THREADS'] = '1'   # numpy/scipy --- OpenBLAS
os.environ['MKL_NUM_THREADS'] = '1'        # MKL（numpy、scipy、pytorch）
os.environ['NUMEXPR_NUM_THREADS'] = '1'    # numexpr
os.environ['JOBLIB_MULTIPROCESSING'] = '1' # joblib/scikit-learn

from main_eval_function import get_case_level_results

task_id = sys.argv[1]
infer_dir = sys.argv[2]

get_case_level_results(
    task_id=task_id,
    infer_dir=infer_dir,
    )
