# Trustworthy Machine Learning through Data-Specific Indistinguishability

**ICML 2025** · [Paper](https://proceedings.mlr.press/v267/xiao25h.html) · Hanshen Xiao, Zhen Yang, G. Edward Suh

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of **Data-Specific Indistinguishability (DSI)**, a framework that provably bounds how much any individual training sample can influence a trained model. Unlike worst-case differential privacy, DSI calibrates the guarantee to the actual data, which yields much better utility at the same protection level.

This repository contains the multi-GPU / multi-node training pipeline for the three experiments in the paper:

| Task | What it shows |
|---|---|
| `cifar10` | DSI training vs. DP-SGD on CIFAR-10. DSI beats DP-SGD at every ε, by up to **+7.9 pts** accuracy. |
| `llm` | DSI fine-tuning of language models (GPT-2 / OPT) to bound memorization of training data. |
| `backdoor` | DSI as a defense against data-poisoning / backdoor attacks (built on BackdoorBench). |

## Setting Up the Environment

Run the following to configure the environment. `requirements_1.txt` is sufficient for the `cifar10` and `llm` tasks; `requirements_2.txt` is needed for the `backdoor` task.

```
conda create --name dsi_env python=3.9
conda activate dsi_env
pip install -r requirements_1.txt
```

Because of the high computational cost, the training algorithm is implemented for CUDA only. `--save-dir/output_r0.txt` is the log file of the main process; the other output files hold the logs of helper processes.

## Reproducing the `cifar10` Task Results

Train a model with DSI on one node (machine) with 8 GPUs:
```
    ./run_dsi_cifar10_single_node.sh
```
This task can take hours when fewer GPUs are available.
To customize training or change arguments, see [Clarification of Required Arguments](#clarification-of-required-arguments) and `parser_config.py`, then edit `run_dsi_cifar10_single_node.sh`.

## Reproducing the `llm` Task Results

Train a model with DSI on one node (machine) with 8 GPUs:
```
    ./run_dsi_llm_single_node.sh
```
To customize training or change arguments, see [Clarification of Required Arguments](#clarification-of-required-arguments) and `parser_config.py`, then edit `run_dsi_llm_single_node.sh`.

## Reproducing the `backdoor` Task Results

Train a model with DSI on one node (machine) with 8 GPUs:
```
    ./run_dsi_backdoor_single_node.sh
```
To customize training or change arguments, see [Clarification of Required Arguments](#clarification-of-required-arguments) and `parser_config.py`, then edit `run_dsi_backdoor_single_node.sh`.
This task loads the pretrained models in `pretrain/` and uses [BackdoorBench](https://github.com/SCLBD/BackdoorBench) for the backdoor attack implementations. Clone the BackdoorBench repository into the current directory first.

## Clarification of Required Arguments
- __`--task`__: The experiment from the paper to run. Choices = [`cifar10`, `llm`, `backdoor`]
### Multi-GPU / Multi-Node Arguments
- __`--master-addr`__: IP address or hostname of the master node, which coordinates communication among worker nodes. Defaults to `localhost`, which works on a single machine. __When running on multiple nodes, set it to the master node's address and pass a unique `--rank-node` to the script on each node (from 0 to the number of nodes minus 1, with the master node using `--rank-node=0`).__
- __`--master-port`__: Port on the master node used for TCP communication between processes across GPUs and nodes. Defaults to `29500`.
- __`--rank-node`__: Rank of the current node (machine).
- __`--gpu-per-node`__: Number of usable GPUs per node. Uses `cuda:0` through `cuda:{gpu_per_node-1}`.
### Training Arguments
- __`--epochs`__: Number of training epochs.
- __`--batch-size`__: Regular batch size without `--full-mode`; subgroup size with `--full-mode`. The subgroup technique does not apply to the `backdoor` task (only one subgroup).
- __`--physical-size`__: For the `cifar10` task, set it smaller when CUDA memory is limited. For the `llm` task, set it to 1.
- __`--lr`__: Learning rate. Set to 1 for `--full-mode`.
- __`--mgn`__: Maximum gradient norm for the (global) update clip. Set a large number to disable clipping.
- __`--num-local-iter`__: Number of local iterations; `--full-mode` is enabled automatically when this is more than 1.
- __`--full-mode`__: Enable local updates. Set to `True` automatically when `--num-local-iter` is more than 1.
- __`--batch-enhancement`__: Number of subgroups; used only in the `cifar10` task.
- __`--eps`__: Trustworthiness guarantee level. Choices = range(9), where 0 represents $+\infty$ (no noise) for convenience.
- __`--r`__: Resume from the checkpoint in `--save-dir`.
- __`--save-dir`__: Directory for logs and checkpoints.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{xiao2025dsi,
  title     = {Trustworthy Machine Learning through Data-Specific Indistinguishability},
  author    = {Xiao, Hanshen and Yang, Zhen and Suh, G. Edward},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  year      = {2025}
}
```

## License

This project is released under the [MIT License](LICENSE).
