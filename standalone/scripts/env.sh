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
# The GPUs are shared with other users: take the one with the least memory in use.
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
