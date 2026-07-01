# CUDA Matrix Multiplier

CUDA implementations of vector addition and matrix multiplication, built on the
[libwb](https://github.com/abduld/libwb) test harness (bundled under `source/libwb`).

## Layout

```
source/
  VectorAdd/                   element-wise vector addition kernel
  BasicMatrixMultiplication/    naive (non-tiled) matrix multiplication kernel
  TiledMatrixMultiplication/    shared-memory tiled matrix multiplication kernel
  libwb/                        dataset import/export and timing/logging harness
  CMakeLists.txt
datasets/                      sample input/output test datasets for each kernel
```

## Build

Requires the CUDA Toolkit and CMake.

```bash
mkdir build && cd build
cmake ../source
cmake --build . --config Release
```

## Run

Each target reads its inputs from the matching `datasets/<Kernel>/Dataset/<n>/` folder:

```bash
./VectorAdd_Template -e ../datasets/VectorAdd/Dataset/0/output.raw \
  -i ../datasets/VectorAdd/Dataset/0/input0.raw,../datasets/VectorAdd/Dataset/0/input1.raw -t vector

./BasicMatrixMultiplication_Template -e ../datasets/BasicMatrixMultiplication/Dataset/0/output.raw \
  -i ../datasets/BasicMatrixMultiplication/Dataset/0/input0.raw,../datasets/BasicMatrixMultiplication/Dataset/0/input1.raw -t matrix

./TiledMatrixMultiplication_Template -e ../datasets/TiledMatrixMultiplication/Dataset/0/output.raw \
  -i ../datasets/TiledMatrixMultiplication/Dataset/0/input0.raw,../datasets/TiledMatrixMultiplication/Dataset/0/input1.raw -t matrix
```

## Notes

- `TILE_WIDTH` is fixed at 16 for the tiled kernel.
- All three kernels use `__restrict__`-qualified pointers and check CUDA API/launch
  errors via `wbCheck`/`cudaGetLastError`.
