# Free-Threaded Serving

On [free-threaded Python](https://docs.python.org/3/howto/free-threading-python.html), `vllm serve` can run its engines and API servers as threads of one process.

By default vLLM starts a process for each engine and each API server, because Python's global interpreter lock (GIL) lets only one thread of a process run Python code at a time. The processes send each other every request and the results of every step, which have to be serialized and copied. Without the GIL, threads can do the same work and pass references.

## Usage

Start Python with `PYTHON_GIL=0` and use the same command as always:

```bash
PYTHON_GIL=0 vllm serve $MODEL --data-parallel-size 2 --api-server-count 4
```

This starts two engines, each on a GPU of its own, and four API servers. The log says how many threads are used:

```text
Serving from one process: ThreadedLayout(engines=2, api_servers=4, tokenizer_threads=16, mm_threads=8, hash_threads=8)
```

`PYTHON_GIL=0` is important. Without it, any library that does not declare support for free threading turns the GIL on for the whole process as soon as it is imported, even while the server answers requests. vLLM logs an error if that has happened.

## What runs where

| Threads | How many | Work |
| --- | --- | --- |
| API servers | `--api-server-count`, by default one per engine | HTTP, chat templates, streaming |
| Tokenizer | `--renderer-num-workers`, by default a quarter of the CPUs, at most 16 | Every prompt is tokenized on its own |
| Multi-modal | A quarter of the CPUs, at most 8 | Images, video and audio, with one cache for all API servers |
| Prepare | 4 per engine, at most a quarter of the CPUs | Hashing prompts for the prefix cache |
| Engine | One per GPU | Scheduling |
| Model | One per GPU | Running the model while the engine schedules the next step |
| Output | One per engine and API server | Turning tokens into text and log probabilities |

A model thread keeps one CPU core busy while its engine has requests.

## When processes are used

vLLM starts processes as usual, and says why in the log, for:

- Tensor and pipeline parallelism, and `--distributed-executor-backend`
- Several nodes, and external or hybrid load balancing
- Expert parallelism, and mixture-of-experts models with several engines. The engines divide the experts of such a model among them
- KV cache transfer and offloading, `--enable-dbo`, `--numa-bind`, and `--offload-group-size` with several engines
- GPUs other than NVIDIA's

`VLLM_USE_THREADED_SERVER=0` always uses processes. With `VLLM_USE_THREADED_SERVER=1` the server does not start if it cannot run in one process. This setting also allows mixture-of-experts models with several engines. Each engine then holds all experts, which takes more GPU memory.

## Limitations

- DeepGEMM is not used with several engines.
- The PyTorch profiler records all threads in one trace, but no Python stacks.
- If one engine fails, the whole server ends, as it does with processes.
