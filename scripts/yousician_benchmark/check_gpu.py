"""Fail closed before importing benchmark/model code."""
import argparse
import json
import re

PATTERNS = {'a100': r'\bA100\b', 'a6000': r'\bRTX A6000\b',
            '3090': r'\bGeForce RTX 3090\b(?! Ti)', 'a30': r'\bA30\b'}
CAPABILITIES = {'a100': (8, 0), 'a6000': (8, 6), '3090': (8, 6), 'a30': (8, 0)}


def validate(name, capability, expected):
    if expected not in PATTERNS:
        raise ValueError(f'Unsupported requested GPU type: {expected}')
    if not re.search(PATTERNS[expected], name, re.IGNORECASE) or tuple(capability) != CAPABILITIES[expected]:
        raise ValueError(f'GPU mismatch: requested {expected}, got {name}, capability {capability}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('expected', choices=PATTERNS)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA GPU is required')
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    validate(name, capability, args.expected)
    print(json.dumps(dict(gpu=name, compute_capability=capability, requested_type=args.expected,
                          torch=torch.__version__, cuda=torch.version.cuda)), flush=True)
