"""Run an LLM on the TSAR-1M test split with the values only, then score it.

python experiments/llm/infer.py --model Qwen/Qwen3-0.6B --kind uni
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import runner


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    runner.add_infer_args(ap, mllm=False)
    runner.run_inference(ap.parse_args(), mllm=False)


if __name__ == "__main__":
    main()
