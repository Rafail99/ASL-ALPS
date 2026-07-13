#!/usr/bin/env bash
# Build PyRadiomics 3.1.0 from source on Python 3.12.
# Needed because 3.1.0 has no cp312 wheel, its PyPI sdist ships WITHOUT the C headers
# (radiomics/src/cmatrices.h, cshape.h), and its vendored versioneer.py calls
# configparser.SafeConfigParser() which was removed in Python 3.12.
#
# Prereqs (from requirements.txt, install these FIRST into the target venv):
#   numpy==1.26.4  "cython<3"  pykwalify  SimpleITK==2.5.4  PyWavelets  six
#
# Usage:  bash build_pyradiomics.sh /path/to/venv/bin/python
set -euo pipefail
PYBIN="${1:-python}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cd "$TMP"

echo "[0/4] ensure build backend present (py3.12 venvs no longer ship setuptools by default)"
"$PYBIN" -m pip install -q "setuptools>=68" wheel

echo "[1/4] fetch sdist"
curl -sL -o pyradiomics-3.1.0.tar.gz \
  "https://files.pythonhosted.org/packages/03/c1/20fc2c50ab1e3304da36d866042a1905a2b05a1431ece35448ab6b4578f2/pyradiomics-3.1.0.tar.gz"
tar xzf pyradiomics-3.1.0.tar.gz
cd pyradiomics-3.1.0

echo "[2/4] patch versioneer (SafeConfigParser -> ConfigParser) + setup.py (drop versioneer, pin version, add src include dir)"
sed -i.bak 's/SafeConfigParser/ConfigParser/g' versioneer.py
"$PYBIN" - <<'PYEOF'
s = open("setup.py").read()
s = s.replace("import versioneer\n", "").replace("commands = versioneer.get_cmdclass()\n", "")
s = s.replace("  version=versioneer.get_version(),\n", "  version='3.1.0',\n").replace("  cmdclass=commands,\n", "")
s = s.replace('incDirs = [sysconfig.get_python_inc(), numpy.get_include()]',
              'incDirs = [sysconfig.get_python_inc(), numpy.get_include(), "radiomics/src"]')
open("setup.py", "w").write(s)
PYEOF

echo "[3/4] fetch C headers missing from the sdist (from the v3.1.0 GitHub tag)"
for h in cmatrices cshape; do
  curl -sfL -o "radiomics/src/$h.h" \
    "https://raw.githubusercontent.com/AIM-Harvard/pyradiomics/v3.1.0/radiomics/src/$h.h"
done

echo "[4/4] build + install (no build isolation so it uses the pinned numpy 1.26.4)"
"$PYBIN" -m pip install --no-build-isolation --no-deps .

# verify from a neutral directory (NOT the source tree) so we import the INSTALLED package,
# not the local uncompiled radiomics/ source folder.
cd /
"$PYBIN" - <<'PYEOF'
import radiomics
from radiomics import featureextractor, _cmatrices, _cshape
print("PyRadiomics", radiomics.__version__, "with C extensions: import OK")
PYEOF
echo "DONE."
