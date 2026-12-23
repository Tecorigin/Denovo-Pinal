# SDAA 验证脚本

这些脚本对应 `sdaa/SDAA_ADAPTATION.md` 中的性能与精度结果。所有脚本会自动
`chdir` 到仓库根目录（`.. / ..`），因此在任意目录调用均可。

前置条件：

- 已按 `sdaa/SDAA_INFERENCE.md` 配好 SDAA 环境、`t2s_ext` 与模型路径。
- 环境变量：`PINAL_DEVICE=sdaa`、`SDAA_VISIBLE_DEVICES=0,1,2,3`、
  `PINAL_MODEL_ROOT`、`T2struct_NAME=T2struct-15.5B`、`PINAL_T2STRUCT_PIPELINE=auto`。
- 默认全量优化：`T2S_GEMM=padd`、`T2S_PATCHES=1`、`T2S_AUDIT=1`，其余开关默认开启。

| 脚本 | 用途 |
|---|---|
| `benchmark_pinal.py` | 单用例 Actin B=5 端到端基准（加载/T2S/SaProt/TOTAL） |
| `bench_all_cases.py --mode perf --out X.json` | 9 用例（Actin/ADH×5/PETase/H protein/GFP）端到端性能 |
| `bench_all_cases.py --mode acc --out X.json` | 9 用例固定长度采样，产出结构序列；用于构造精度对照输入 |
| `acc_tf.py --structures X.json --outdir DIR` | 对给定结构序列做 teacher-forcing，保存 logits/NLL/summary |
| `compare_tf.py --ref DIR_REF --opt DIR_OPT` | 对比两套路径的 logits/NLL/top-k/KL |
| `graph_acc.py --cases-json X.json --out Y.json` | 对 9 用例比较 graph decode 与 eager 的逐 token logits |
| `compare_cases.py --ref X_ref.json --opt X_opt.json` | 比较两套端到端结果的序列一致性、logp 差与加速比 |

精度对照的参考路径（未优化基线）环境变量：

```bash
export T2S_GEMM= T2S_PATCHES=0 T2S_AUDIT=0 T2S_FAST_SELF=0 T2S_FAST_CROSS=0 \
       T2S_GRAPH_DECODE=0 PINAL_FAST_PAD_PREP=0 PINAL_SCALED_RESTORED=0
```

注意：随机采样默认 `top_k=40`、vocab 只有 25，bf16 级别差异即可导致第 60 步以后
出现 token 翻转；跨路径精度请以 teacher-forcing（`acc_tf.py`）和 `graph_acc.py`
的同前缀 logits 对比为准，不要用单次随机采样序列是否相同来判定正确性。
