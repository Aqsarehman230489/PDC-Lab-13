# PDC Lab 13: GPU Architecture and Introduction to CUDA

Air University, Department of Computer Science. Introduction to Parallel and Distributed Computing (CS426L), VII-C (Fall 2026).
Student: Aqsa Rehman (233171). Language: CUDA C (nvcc), Python 3 for the chart.

## Files

| File | Task |
| --- | --- |
| thread_index.cu | Task 1: print the global index of every thread |
| device_info.cu | Task 2: GPU memory hierarchy and device properties |
| vecadd.cu | Task 3: vector addition with host-device transfers |
| block_sweep.cu, plot_sweep.py | Task 4: block size sweep and chart |
| image_kernels.cu | Task 5 (optional): grayscale and 3x3 box blur |
| run_lab13.sh, summarize.py | runs every task and saves the outputs in outputs/ |

## How to run

```bash
# needs an NVIDIA GPU with a driver, nvcc (sudo apt install nvidia-cuda-toolkit) and python3 with matplotlib
bash run_lab13.sh
```

Or build one task by hand, for example:

```bash
nvcc -O2 -arch=native vecadd.cu -o vecadd
./vecadd | tee vecadd.txt
```
