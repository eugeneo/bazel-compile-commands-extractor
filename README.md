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
--------------------------------------------------------------------------
Benchmark                                Time             CPU   Iterations
--------------------------------------------------------------------------
BM_AssignDirect<int, 10>               139 ns          139 ns      4609691
BM_AssignDirect<int, 100>            10180 ns        10180 ns        68127
BM_AssignDirect<int, 1000>         1097323 ns      1097318 ns          633
BM_AssignDirect<int, 10000>      154922307 ns    154922350 ns            4
BM_AssignDirect<uint, 10000>     160936022 ns    160935940 ns            5
BM_AssignDirect<int8_t, 10000>   211404800 ns    211403233 ns            3
BM_AssignDirect<int16_t, 10000>  123704290 ns    123704220 ns            5
BM_AssignDirect<float, 10000>    182835817 ns    182834300 ns            3
BM_AssignDirect<double, 10000>   252633969 ns    251895433 ns            3
BM_Assign10000p2Transposed       689925909 ns    689919100 ns            1
BM_AssignToTransposed            624830008 ns    608967700 ns            1
BM_AssignTransposedToTransposed 1247721672 ns   1247715500 ns            1
```

Q Learning:

https://cs.stanford.edu/people/karpathy/convnetjs/demo/rldemo.html