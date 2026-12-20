"""Run with python -m src.models from the project root."""
import argparse
from pathlib import Path
from .data import STATES, synthetic
from .fit import MODELS, SEEDS, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    tasks.add_parser('synthetic').add_argument('--out', type=Path, required=True)
    for cmd in ['train', 'predict', 'evaluate']:
        p = tasks.add_parser(cmd)
        p.add_argument('--data', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--states', nargs='+', choices=STATES, default=STATES)
        p.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
        p.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
        if cmd != 'train':
            p.add_argument('--weights', type=Path, required=True)
            p.add_argument('--split', choices=('val', 'test'), required=True)
    args = vars(parser.parse_args())
    task = args.pop('task')
    if task == 'synthetic':
        return synthetic(**args)
    if task == 'train':
        return train(**args)
    from .evaluate import run
    run(**args, score=(task == 'evaluate'))


if __name__ == '__main__':
    main()
