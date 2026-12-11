# PhysCoder

Code and example data for **PhysCoder: Monocular Video-to-Simulation via Agentic Algorithm Discovery**
([paper](https://arxiv.org/abs/2612.16566), [project page](https://davidfox-66.github.io/PhysCoder/)). It contains the full method, the evaluation against ground
truth, and one example video per dataset. The paper evaluates on 100 videos (CLEVRER 33, Physion++ 33, PhysInOne 34),
and the project page shows selected results.

## Contents

| Path | What it is |
|---|---|
| `workspace/` | What the agent's sandbox receives, namely `program.md` (its instructions), `API.md` (the interface), `reconstruct.py` (A⁰), `algorithm/` (the library of methods, which the agent edits) and `physcoder/` (the fixed harness) |
| `tools/` | The session driver, sandbox creation, and the Claude Code backend with its jail |
| `data/` | Evaluations over many videos, and the metrics against ground truth |
| `configs/` | Evaluation configs for each dataset's example video, and the model's chat template |
| `examples/` | One packed example per dataset, unpacked by `examples/unpack.py` |
| `setup_env.sh`, `serve_qwen.sh` | Environment setup, and the model server |

## Setup

This needs Linux, an NVIDIA GPU with CUDA 13 drivers, git and Node.js. The paper's runs used two NVIDIA GH200
superchips each.

```
bash setup_env.sh physcoder                 # the method's conda env
bash setup_env.sh vllm ~/venv-vllm          # vLLM, to serve the agent's model
npm install -g @anthropic-ai/claude-code@2.1.318
```

Data lives under `$PHYSCODER_DATA` (default `~/physcoder_data`). Unpack the examples there.

```
export PHYSCODER_DATA=~/physcoder_data
conda run -n physcoder python examples/unpack.py
```

Each example holds the inputs the agent receives and the ground truth it is scored against.

## Running A⁰ alone

```
cd workspace
PHYSCODER_CACHE_ROOT=$PHYSCODER_DATA/built/clevrer/cache PHYSCODER_VIDEO_ID=1 \
    conda run --no-capture-output -n physcoder python reconstruct.py
```

This prints the score and saves the run's record under `workspace/runs/`.

## Running PhysCoder

1. Serve the model from vLLM's venv, and export the two variables it prints. The harness points Claude Code at this
   server, so the whole session runs on Qwen3.8-Flash-Next.

   ```
   source ~/venv-vllm/bin/activate
   bash serve_qwen.sh 8000
   ```

2. Run the evaluation on an example video, from the repository's root.

   ```
   conda run --no-capture-output -n physcoder python data/eval.py run configs/evals/example_clevrer.toml
   conda run --no-capture-output -n physcoder python data/eval.py status example_clevrer
   ```

   Each video gets its own sandbox and jail. The harness runs A⁰, gives the agent one 30-minute session, and keeps the
   best-scoring submission. Records go to `$PHYSCODER_DATA/evals/<name>/`. The `example_<dataset>.toml` configs run
   each dataset's example video.

   To run one session without a config, use the command below. With `--agent scripted` in place of the last line, it
   runs as a dry run without a model.

   ```
   conda run --no-capture-output -n physcoder python tools/session.py run clevrer_1 --video 1 \
       --cache-root $PHYSCODER_DATA/built/clevrer/cache --session-timeout 1800 \
       --agent claude-code --model qwen3.8-flash-next --effort medium --backend vllm
   ```

## Evaluation against ground truth

```
conda run --no-capture-output -n physcoder python data/eval.py derive example_clevrer
```

This simulates every submission over the whole clip and scores it against the ground truth (`data/metrics.py`), after
aligning it to the true world through its camera with one fitted scale. The metrics include position and velocity
RMSE, collision F1, mask IoU, average symmetric surface distance and mask F1. Results go to
`$PHYSCODER_DATA/evals/<name>/`.

## Citation

```bibtex
@article{fox2026physcoder,
  title   = {PhysCoder: Monocular Video-to-Simulation via Agentic Algorithm Discovery},
  author  = {Fox, David and Lin, Kevin Qinghong and Santos-Rodriguez, Raul and Comi, Mauro and Torr, Philip and Yang, Mengyue},
  journal = {arXiv preprint arXiv:2612.16566},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.16566}
}
```

## Licence

Released under the [MIT License](LICENSE).
