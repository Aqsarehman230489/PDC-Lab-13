#!/usr/bin/env bash
# run_lab13.sh - runs every step of Lab 13 and saves all outputs in ./outputs
# usage (WSL Ubuntu or Colab terminal):  bash run_lab13.sh
cd "$(dirname "$0")" || exit 1
export PATH=/usr/local/cuda/bin:$PATH
OUT=outputs
mkdir -p "$OUT" build

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found. install it first:  sudo apt update && sudo apt install -y nvidia-cuda-toolkit"
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found. you need an NVIDIA GPU with a current driver (or a Colab GPU runtime)."
    exit 1
fi

echo "=================== environment ==================="
{ echo "\$ nvidia-smi"; nvidia-smi; } 2>&1 | tee "$OUT/nvidia_smi.txt"
{ echo "\$ nvcc --version"; nvcc --version; } 2>&1 | tee "$OUT/nvcc_version.txt"
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv 2>&1 | tee "$OUT/gpu_query.txt"
{ echo "\$ lscpu | grep -i \"model name\\|cache\""; lscpu | grep -i "model name\|cache"; } 2>&1 | tee "$OUT/lscpu.txt"
{ echo "\$ free -h"; free -h; } 2>&1 | tee "$OUT/free.txt"
{ echo "\$ nproc"; nproc; } 2>&1 | tee "$OUT/nproc.txt"

# -arch=native needs nvcc 11.5 or newer, fall back to the compute capability otherwise
ARCH="-arch=native"
echo 'int main(void){return 0;}' > build/arch_test.cu
if ! nvcc -O2 $ARCH build/arch_test.cu -o build/arch_test >/dev/null 2>&1; then
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
    ARCH="-arch=sm_$cc"
fi
echo "using nvcc flag: $ARCH"

echo; echo "=================== task 1 ==================="
nvcc -O2 $ARCH thread_index.cu -o thread_index || exit 1
./thread_index | tee "$OUT/thread_index.txt"
./thread_index > "$OUT/thread_index_run2.txt"
for cfg in "3 4" "2 8" "1 40" "4 32"; do
    read -r b t <<< "$cfg"
    sed -e "s/^#define BLOCKS .*/#define BLOCKS $b/" \
        -e "s/^#define THREADS .*/#define THREADS $t/" \
        thread_index.cu > "build/ti_${b}x${t}.cu"
    nvcc -O2 $ARCH "build/ti_${b}x${t}.cu" -o "build/ti_${b}x${t}" || exit 1
    "./build/ti_${b}x${t}" > "$OUT/thread_index_${b}x${t}.txt"
    echo "saved $OUT/thread_index_${b}x${t}.txt"
done

echo; echo "=================== task 2 ==================="
nvcc -O2 $ARCH device_info.cu -o device_info || exit 1
./device_info | tee "$OUT/device_info.txt"

echo; echo "=================== task 3 ==================="
nvcc -O2 $ARCH vecadd.cu -o vecadd || exit 1
./vecadd | tee "$OUT/vecadd.txt"
for n in 1048576 4194304 16777216 33554432; do
    nvcc -O2 $ARCH -DN=$n vecadd.cu -o "build/vecadd_$n" || exit 1
    "./build/vecadd_$n" > "$OUT/vecadd_${n}_run1.txt"
    "./build/vecadd_$n" | tee "$OUT/vecadd_${n}.txt"     # second run is the one we record
done

echo; echo "=================== task 4 ==================="
nvcc -O2 $ARCH block_sweep.cu -o block_sweep || exit 1
./block_sweep > "$OUT/sweep_run1.txt"
./block_sweep | tee "$OUT/sweep.txt"                      # second run is the one we record
if python3 -c "import matplotlib" 2>/dev/null; then
    python3 plot_sweep.py "$OUT/sweep.txt" -o "$OUT/sweep" | tee "$OUT/sweep_table.txt"
else
    echo "matplotlib missing: run  sudo apt install -y python3-matplotlib  and then re-run this script"
fi

echo; echo "=================== task 5 (optional) ==================="
nvcc -O2 $ARCH image_kernels.cu -o image_kernels || exit 1
./image_kernels | tee "$OUT/image.txt"
./image_kernels pgm > "$OUT/image_pgm.txt" && mv -f gray.pgm blur.pgm "$OUT/" 2>/dev/null
for s in 8 16 32; do
    m=$((s - 1))
    sed -e "s|dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);|dim3 block($s, $s), grid((W + $m) / $s, (H + $m) / $s);|" \
        -e "s|block 16x16|block ${s}x${s}|" image_kernels.cu > "build/img_$s.cu"
    nvcc -O2 $ARCH "build/img_$s.cu" -o "build/img_$s" || exit 1
    "./build/img_$s" > "$OUT/image_${s}x${s}_run1.txt"
    "./build/img_$s" | tee "$OUT/image_${s}x${s}.txt"     # second run is the one we record
done

echo; echo "=================== summary ==================="
python3 summarize.py "$OUT" | tee "$OUT/summary.txt"

python3 -m zipfile -c PDC_Lab13_results.zip "$OUT" *.cu *.py run_lab13.sh >/dev/null 2>&1
echo; echo "done. send me PDC_Lab13_results.zip (or the whole outputs folder) and your nvidia-smi screenshot."
