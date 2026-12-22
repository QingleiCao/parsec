#!/bin/bash
# build-test.sh LABEL SRC [CMAKE_ARGS...]: build PaRSEC from SRC into build-LABEL / install-LABEL
# (Release, MPI, no GPU, no tests) with the extra CMake arguments, then py-parsec from the sdist
# against it, then tests/test_redistribute.py on 2 ranks three times. Each LABEL gets new
# directories; existing ones are an error.
L=$1; SRC=$2; shift 2
P=$HOME/py-parsec-deps/pregen; B=$P/build-$L; I=$P/install-$L; V=$P/venv-$L
SDIST=$(ls $HOME/py-parsec-deps/bump2/dist/python_parsec-*.tar.gz)
PY=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/python-3.11.9-zyhpao7nopttin6ukrn3jloxvjdcjzpk/bin/python3.11
if [ -e "$B" ] || [ -e "$I" ] || [ -e "$V" ]; then echo "$L: build, install or venv exists"; exit 1; fi
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_INSTALL_PREFIX="$I" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF \
  -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF \
  -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF "$@" > "$B.configure.log" 2>&1 \
  || { echo "$L: configure failed"; tail -5 "$B.configure.log"; exit 1; }
grep -E "BISON|FLEX" "$B.configure.log" | sed "s/^/$L: /"
if ! cmake --build "$B" --parallel 12 > "$B.build.log" 2>&1; then
  echo "$L: PaRSEC build failed:"; grep -E "CMake Error|FATAL|pre-generated|were not made" -A3 "$B.build.log" | head -12; exit 2
fi
cmake --install "$B" > /dev/null 2>&1 || { echo "$L: install failed"; exit 1; }
cd /tmp && $PY -m venv $V && $V/bin/pip install -q --upgrade pip > /dev/null
PARSEC_ROOT=$I PY_PARSEC_BUILD_PARSEC=0 $V/bin/pip install --no-cache-dir "python-parsec[test] @ file://$SDIST" > $P/venv-$L.log 2>&1 \
  || { echo "$L: py-parsec build failed"; tail -5 $P/venv-$L.log; exit 1; }
export PY_PARSEC_TEST_CORES=1
bad=0
for i in 1 2 3; do
  out=$(timeout 180 mpiexec --bind-to none -n 2 $V/bin/python -m pytest -q -p no:cacheprovider $HOME/py-parsec/tests/test_redistribute.py 2>&1 | sed 's/\x1b\[[0-9;]*m//g')
  echo "$out" | grep -qE "[0-9]+ failed" && bad=$((bad+1))
  [ $i = 1 ] && echo "$out" | grep -E "^FAILED" | sort -u | sed "s/^/$L:   /" | head -4
done
echo "$L: $bad of 3 runs failed ($($V/bin/python -c "import py_parsec as p; print(p.build_info()['git_hash'])"))"
