"""Run a multimodal model on the TSAR-1M test split with the rendered images attached, then score it.

python experiments/mllm/infer.py --model <model> --kind uni
python experiments/mllm/infer.py --model <model> --kind uni --images line_plot
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.evaluation import runner


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    runner.add_infer_args(ap, mllm=True)
    runner.run_inference(ap.parse_args(), mllm=True)


if __name__ == "__main__":
    main()
