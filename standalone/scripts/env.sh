# Toolchain and reference data paths on the A100 server; adjust them for another machine.
CDS=$HOME/cd-standalone
CD_SP=$CDS/toolchain/lib/python3.12/site-packages
export PATH=$CDS/cuda/bin:$PATH
export CD_CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=$CDS/cuda/bin/nvcc -DCUDAToolkit_ROOT=$CDS/cuda \
-DCD_TRT_INCLUDE=$CDS/trt-oss/include -DCD_TRT_LIB_DIR=$CD_SP/tensorrt_libs \
-DCD_NVIMGCODEC_ROOT=$CD_SP/nvidia/nvimgcodec"
export LD_LIBRARY_PATH=$CD_SP/tensorrt_libs:$CD_SP/nvidia/nvimgcodec:$CD_SP/nvidia/nvjpeg2k/lib:$CDS/cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CD_GOLDEN=$CDS/golden
export CD_ENGINES=$CDS/engines
export CD_SAFE=/data/s2get/Sentinel-2/MSI/L1C/2019/06/25/S2B_MSIL1C_20190625T045709_N0500_R119_T44PNB_20230507T155427.SAFE
export CD_PY=$HOME/clouds-decoded-bench/.venv/bin/python
export CD_PY_OUTPUTS=$HOME/cd-bench/runs/main-t32
# SAFE=Python outputs of a partial swath tile and a nearly clear tile, also compared by check_all.sh.
L1C=/data/s2get/Sentinel-2/MSI/L1C
export CD_EXTRA_SCENES="$L1C/2020/01/14/S2B_MSIL1C_20200114T083219_N0500_R021_T37UDB_20230601T024705.SAFE=$HOME/cd-bench/runs/edge-t37udb
$L1C/2016/05/04/S2A_MSIL1C_20160504T143802_N0500_R096_T21PTT_20231003T083844.SAFE=$HOME/cd-bench/runs/clear-t21ptt"
# The GPUs are shared with other users: take the one with the least memory in use.
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
