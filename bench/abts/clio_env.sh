# source me: clio-core build with the CAE dataverse:// source (clio-core PR #1429)
B=${CLIO_CORE_BIN:-$HOME/clio-core.dataverse/build/bin}
export LD_LIBRARY_PATH=$B:/opt/aurora/26.181.0/oneapi/compiler/latest/lib:/home/hyoklee/miniconda3/envs/iowarp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$B:$PATH
export PYTHONPATH=$B:$HOME/aurora/bench/golf
export CLIO_SERVER_CONF=$HOME/aurora/bench/abts/clio_abts.yaml
export CAE_DATAVERSE_CACHE=${ABTS_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/abts}/dvcache
