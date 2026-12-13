#!/bin/bash
# Build the perovx venv on an Alliance cluster (tested on Vulcan, StdEnv/2023, python/3.12), on the login node.
#
# The Alliance Python refuses PyPI manylinux wheels (its _manylinux.py says "not compatible"), so pip would compile numpy,
# scipy and lightgbm from source. The local wheelhouse has other versions than the ones pinned in pyproject.toml
# (e.g. lightgbm 4.5.0, pandas 3.x), which change the models. This script shadows _manylinux.py for this one pip
# install only, so the exact pinned PyPI wheels are used. Nothing else on the system is changed.
set -euo pipefail
REPO=${REPO:-$HOME/scratch/perovskite}
VENV=${VENV:-$HOME/scratch/perovx-venv}
SHIM=${SHIM:-$HOME/scratch/pyshim}

mkdir -p "$SHIM"
cat > "$SHIM/_manylinux.py" <<'PY'
# perovx venv build only: allow PyPI manylinux wheels up to the node's glibc (2.37 on Vulcan).
manylinux1_compatible = True
manylinux2010_compatible = True
manylinux2014_compatible = True
def manylinux_compatible(major, minor, arch):  # PEP 600
    return (major, minor) <= (2, 37)
PY

module load StdEnv/2023 python/3.12
rm -rf "$VENV"
python -m venv "$VENV"
source "$VENV/bin/activate"
export PYTHONPATH="$SHIM${PYTHONPATH:+:$PYTHONPATH}" PIP_CONFIG_FILE=/dev/null   # PyPI, not the Alliance wheelhouse
pip install -q --upgrade pip
pip install -q -e "$REPO[dev]"
python -c "import numpy, pandas, lightgbm, sklearn, shap; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'lightgbm', lightgbm.__version__, 'sklearn', sklearn.__version__, 'shap', shap.__version__)"
