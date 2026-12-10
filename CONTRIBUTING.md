# Contributing

Issues and pull requests are welcome. This repository holds benchmark configs and
orchestration; model architectures and training engines belong in
[visin-fusion](https://github.com/visin-platform/visin-fusion).

## Local checks

Use Python 3.11. The offline tests need only the standard library; they do not
install PyTorch, download data, use a GPU, or contact Visin.

```sh
python3 -m unittest discover -s tests -v
python3 -m pip install 'ruff>=0.6,<1'
ruff check .
bash -n setup.sh slurm.sh
```

For real training, follow the README: `./setup.sh` installs `requirements.lock`, every package at a locked
version. Record the dataset, config, GPU, commit, seed, and command when reporting a result. Training and
dataset downloads are separate from CI.

To change a dependency, edit `requirements.txt` and recompile the lock with the command at its top. CI fails when
the lock no longer matches `requirements.txt`, which is also what a Dependabot bump of `requirements.txt` shows
until someone recompiles the lock on its branch.

When changing a benchmark setting, explain the scientific reason and update the
README's tables if needed. Preserve unique log directories and the RGB/LiDAR/fusion
config matrix. Include a small runner regression test for changes to orchestration.
Never include credentials, downloaded datasets, generated logs, or checkpoints.
