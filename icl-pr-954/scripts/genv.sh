source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PARSEC_MCA_device_cuda_memory_use=40 PARSEC_MCA_device_hip_memory_use=60
