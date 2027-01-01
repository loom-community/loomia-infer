# loomia-infer

[English](README.md) | [简体中文](README.zh-CN.md)

教学规模的推理引擎：KV cache、prefill/decode 分离、确定性采样、逐 token 流式输出、
迭代级 continuous batching、最小 OpenAI 兼容 `/v1/completions` 端点，以及
TTFT/TPOT/吞吐统计。

**不是生产级实现。** 不附带任何真实 checkpoint，**不宣称任何质量或性能结果**。
完整设计与 KV cache 决策记录见 `DESIGN.md`。

## 范围

| 在范围内                                         | 不在范围内                                    |
| ------------------------------------------------ | --------------------------------------------- |
| 每请求 KV cache + 位置校验                       | 量化、投机解码                                |
| Prefill / decode 分离                            | 张量并行、FlashAttention、完整 PagedAttention |
| `temperature` / `top_k` / `top_p` / `seed`       | 多模型路由、大而全的 provider 抽象            |
| 逐 token 流式输出                                | 鉴权、TLS、高可用、自动扩缩容、分布式服务     |
| 有界准入的 continuous batching                   | 跨序列的 fused tensor batching                |
| 标准库 HTTP `POST /v1/completions`（JSON + SSE） | 训练、评测、部署                              |
| 每请求 TTFT / TPOT / 吞吐                        | 排行榜、benchmark 宣称                        |

仅标准库的核心共 **561 行**，分布在各运行时模块（预算：600 行以内）；可选的
`LoomiaAdapter` 边界另加 206 行。核心的运行时依赖除 Python ≥3.11 外**为零**。
测试用 `unittest`；可选 adapter 只在其边界处导入 loomia/Torch。

## 目录结构

```
src/loomia_infer/
  cache.py      KVCache：有序 K/V 行、位置校验、容量规则
  adapter.py    ModelAdapter 协议 + 可选 LoomiaAdapter 边界
  sampling.py   SamplingParams + sample()
  engine.py     Request/Token，先 prefill 后 decode，流式生成器
  scheduler.py  准入、按迭代退休、补位、背压
  metrics.py    RequestTimer -> TTFT/TPOT/吞吐
  server.py     ThreadingHTTPServer + /v1/completions（JSON 或 SSE）
tests/
  toy_model.py      确定性纯 Python 参考 adapter（测试脚手架）
  test_*.py         契约测试
  mutate_cache.py   KV gate 的 mutation 测试装置
```

## 本地命令

在本目录（`loomia-infer/`）下运行所有命令：

```sh
# 完整测试套件（51 个测试）
PYTHONPATH=src python3 -m unittest discover -s tests -t . -v

# 单独跑强制 KV gate：cache-off 与 cache-on 的 logits 等价性
PYTHONPATH=src python3 -m unittest tests.test_kv_gate -v

# mutation 测试装置：破坏 cache 拼接，预期 RED；恢复后预期 GREEN
PYTHONPATH=src python3 -m tests.mutate_cache

# 语法检查
python3 -m compileall -q src tests

# lint（可选；ruff 默认规则，仓库无 ruff 配置）
ruff check .
```

用确定性 toy adapter 启动端点（无 checkpoint，除 localhost 外无任何网络调用）：

```sh
PYTHONPATH=src:tests python3 -c 'from loomia_infer import serve; from toy_model import ToyAdapter; serve(ToyAdapter(vocab_size=256), port=8000)'
```

```sh
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"hello","max_tokens":8,"temperature":0,"seed":3}'

curl -sN localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"hello","max_tokens":8,"temperature":0,"seed":3,"stream":true}'
```

toy adapter 输出的是任意字节，返回文本通常不是可读语言。这是预期行为：它存在是为了让
cache/scheduler/流式行为可观察，而不是生成有意义的输出。

## 模型边界（以及它挡住了什么）

引擎从不导入任何模型实现，只依赖 `ModelAdapter`：

```python
vocab_size: int; n_layer: int; kv_dim: int; max_context: int
new_cache() -> KVCache
forward(tokens, *, cache=None, start_pos=0) -> list[list[float]]  # (T, vocab_size)
```

这对应为 loomia 提议的增量插座：
`GPT.forward(idx, prefix=None, cache=None, start_pos=0)`。

`LoomiaAdapter` 是对接已安装 loomia checkout 的可选具体边界。它包装
`GPT.forward(idx, prefix=None, cache=None, start_pos=0)` 而不复制模型代码，把 logits
转成纯 Python float 行，并把 loomia 张量 cache 作为私有 sidecar 挂在每个 Infer
`KVCache` 上。版本化 `.pt` 格式用 `LoomiaAdapter.from_checkpoint(path)` 加载；adapter
报告非机密的 `ModelIdentity`。loomia/Torch 不可用时，Infer 核心仍可导入、仍只依赖标准库。

## KV gate 与 mutation 证据

`tests/test_kv_gate.py` 用确定性 toy adapter，在容差 `1e-9` 下**逐位置比较完整 logits**：
cache-off（一次整序列 forward）对 cache-on（prefill + 逐 token decode）。

`tests/mutate_cache.py` 反转 `KVCache.extend` 内部缓存 key 的顺序，破坏 K/V 配对，然后：

1. 运行 gate 并要求**非零**退出（mutation 被杀死）；
2. 在 `finally` 块中恢复原文件，并校验逐字节一致；
3. 运行完整套件并要求退出码 0。

mutation 存活或恢复失败时它都会非零退出，因此一个永久失败的 gate 无法冒充证据。

## 指标

- **TTFT** = 首 token 时间 − 请求开始时间。
- **TPOT** = (末 token 时间 − 首 token 时间) / (输出 token 数 − 1)；不足两个 token 时为 `0`。
- **吞吐** = 输出 token 数 / 请求墙钟秒数。

`RequestTimer` 接受可注入的时钟，因此这些定义是在受控读数下测试的，不靠机器运气。
任何公布的数字都必须同时记录模型/checkpoint、硬件、dtype、batch/并发、prompt/输出长度；
本仓不公布任何数字。

## 诚实的局限

- 迭代级调度，不是 fused batching：adapter 契约是单序列的，每个运行中的请求每次迭代
  只推进一个 decode 步。
- 端点假定 byte 级词表（`vocab_size <= 256`），与 loomia 的 tokenizer 一致；更大的词表
  在构造 server 时直接拒绝。
- 一个 pump 线程独占引擎步进；`submit()` 依赖 GIL 原子的 deque 操作。这里没有无锁
  多 worker 设计。
- 无鉴权、TLS、限流、超时或持久化。请求不记日志。
- 纯 Python float 运算：目标是正确与清晰，不是速度。
- `loomia-eval` 是独立仓库，消费本端点的公开契约；它不导入 Infer 内部实现。
