# DZKP_USS23 final microbenchmark — 2026-11-02

最终实现采用 32/8 压缩、Fiat–Shamir、三方同时生成证明及最多四批次合并通信。
设置 `spdzwise_config.boolean_verification = DZKP_USS23` 启用；默认仍为 ABFL。

同一次最终构建，三方 FactoryMem（单进程），`YACL_NUM_THREADS=4`，各组串行运行，
预热 1 次、正式测量 3 次。每轮各阶段取三方最大值，总耗时为两阶段最大值之和，
表中取三轮中位数；通信量为单方最大发送字节数。输入准备与输出重构不计时，所有输出均核对。

| 电路 W × D / AND bits | 后端 | Online（ms / B） | Verification（ms / B） | Total（ms / B） |
| --- | --- | ---: | ---: | ---: |
| 1024 × 1 / 65,536 | ABY3（semi-honest） | 0.124 / 8,192 | 0.000 / 0 | 0.124 / 8,192 |
| 1024 × 1 / 65,536 | ABFL | 0.062 / 8,192 | 1.472 / 427,322 | 1.534 / 435,514 |
| 1024 × 1 / 65,536 | DZKP_USS23 | 0.155 / 8,757 | 3.704 / 10,064 | 3.859 / 18,821 |
| 1024 × 16 / 1,048,576 | ABY3（semi-honest） | 0.910 / 131,072 | 0.000 / 0 | 0.910 / 131,072 |
| 1024 × 16 / 1,048,576 | ABFL | 1.144 / 131,072 | 14.287 / 5,113,050 | 15.430 / 5,244,122 |
| 1024 × 16 / 1,048,576 | DZKP_USS23 | 4.336 / 140,112 | 57.273 / 10,820 | 61.609 / 150,932 |

两组工作量均落在一个证明批次内，未单独量化跨批次合并收益。这是本地 microbenchmark，
不代表论文 LAN/WAN 测量。Fiat–Shamir 使用随机预言机模型；本具体变体的完整会话健全性归约尚未完成。

See [summary.json](summary.json), [parameters.json](parameters.json), per-party CSV files, and [reproduction](../README.md#small-and-backend-comparison).

Native: {'dzkp': 11, 'config': 6, 'ring_conversion': 34}, total 51 cases passed. Scalar reference: 4 passed. Fresh C++ extension: 7 DZKP_USS23 Python runtime cases passed. No full SecureML or LAN/WAN run.
