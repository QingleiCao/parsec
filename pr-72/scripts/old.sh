#!/bin/bash
# the new test on the parent of ICLDisco/parsec#931
D=$HOME/py-parsec-deps/unwritten; cd $D
if [ ! -e src/pre931 ]; then mkdir src/pre931; git -C $HOME/parsec_lei archive 8bd668a17 | tar x -C src/pre931
cp $HOME/parsec_wt_version/tests/dsl/dtd/dtd_test_tile_version.c src/pre931/tests/dsl/dtd/
python3 - <<'P'
p='src/pre931/tests/dsl/dtd/CMakeLists.txt'; s=open(p).read()
a="parsec_addtest_executable(C dtd_test_data_flush SOURCES dtd_test_data_flush.c)\n"; assert a in s
s=s.replace(a,a+"parsec_addtest_executable(C dtd_test_tile_version SOURCES dtd_test_tile_version.c)\nif( PARSEC_HAVE_CUDA )\n  target_link_libraries(dtd_test_tile_version PRIVATE CUDA::cudart)\nendif()\n")
open(p,'w').write(s)
P
fi
./build.sh pre931-debug $D/src/pre931 Debug && for w in cpu gpu; do ./t.sh pre931-debug $w 2>&1 | grep "^==\|tile_version\|exit\|ssert\|rror"; done
