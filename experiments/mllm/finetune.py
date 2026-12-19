"""LoRA fine-tune a multimodal model on the TSAR-1M train split with the images attached, then test it.

python experiments/mllm/finetune.py --model <model> --kind uni

Running the same command again resumes from the last checkpoint.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import runner


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    runner.add_infer_args(ap, mllm=True)
    runner.add_train_args(ap)
    runner.run_training(ap.parse_args(), mllm=True)


if __name__ == "__main__":
    main()
