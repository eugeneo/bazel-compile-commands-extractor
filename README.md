## Benchmark

M2 Mac Book Pro:

```
Run on (10 X 24 MHz CPU s)
CPU Caches:
  L1 Data 64 KiB
  L1 Instruction 128 KiB
  L2 Unified 4096 KiB (x10)
Load Average: 2.47, 2.10, 2.66
--------------------------------------------------------------------------
Benchmark                                Time             CPU   Iterations
--------------------------------------------------------------------------
BM_Assign10000p2                  46034225 ns     46034200 ns           15
BM_Assign10000p2Transposed       300714125 ns    300714000 ns            2
BM_AssignToTransposed            579452750 ns    579454000 ns            1
BM_AssignTransposedToTransposed  620501000 ns    620501000 ns            1
```

Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz   3.60 GHz

```
Run on (8 X 3600 MHz CPU s)
CPU Caches:
  L1 Data 32 KiB (x8)
  L1 Instruction 32 KiB (x8)
  L2 Unified 256 KiB (x8)
  L3 Unified 12288 KiB (x1)
Load Average: 0.62, 0.31, 0.23
--------------------------------------------------------------------------
Benchmark                                Time             CPU   Iterations
--------------------------------------------------------------------------
BM_Assign10000p2                  81393030 ns     81392944 ns            9
BM_Assign10000p2Transposed       763751745 ns    748549200 ns            1
BM_AssignToTransposed            612236023 ns    612236400 ns            1
BM_AssignTransposedToTransposed 1283405066 ns   1281057000 ns            1
```