"""Let XGBoost use scikit-learn's bundled OpenMP on macOS (no Homebrew needed)."""
import importlib.util
from pathlib import Path
import subprocess
import sys

if sys.platform == 'darwin':
    package = Path(importlib.util.find_spec('xgboost').origin).parent
    library = package / 'lib/libxgboost.dylib'
    omp = package.parent / 'sklearn/.dylibs/libomp.dylib'
    rpath = '@loader_path/../../sklearn/.dylibs'
    if omp.exists() and rpath not in subprocess.check_output(['otool', '-l', str(library)], text=True):
        subprocess.run(['install_name_tool', '-add_rpath', rpath, str(library)], check=True)
    print('OpenMP path checked; importing XGBoost...')
    import xgboost
    print(xgboost.__version__)
