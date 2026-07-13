# failure-point

Robotics research project built on [LeRobot](https://github.com/huggingface/lerobot).

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
source .venv/bin/activate
```

## Notes

- `.venv/` is not tracked; recreate it from `requirements.txt`.
- Datasets, checkpoints, and run artifacts are gitignored — keep them out of the repo.
