"""Fail closed before importing benchmark/model code."""
import argparse
import json
import re

PATTERNS = {'a100': r'\bA100\b', 'a6000': r'\bRTX A6000\b',
            '3090': r'\bGeForce RTX 3090\b(?! Ti)', 'a30': r'\bA30\b'}
CAPABILITIES = {'a100': (8, 0), 'a6000': (8, 6), '3090': (8, 6), 'a30': (8, 0)}


def allowed_types(types):
    if not types or len(set(types)) != len(types) or any(t not in PATTERNS for t in types):
        raise ValueError('GPU_TYPES must contain unique types from a100 a6000 3090 a30')
    return types


def validate(name, capability, allowed=None):
    allowed = allowed_types(list(PATTERNS) if allowed is None else allowed)
    for gpu in allowed:
        if re.search(PATTERNS[gpu], name, re.IGNORECASE) and tuple(capability) == CAPABILITIES[gpu]:
            return gpu
    raise ValueError(f'Unsupported GPU: {name}, capability {capability}; allowed: {allowed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--allowed', nargs='+', default=list(PATTERNS))
    parser.add_argument('--validate-config', action='store_true')
    args = parser.parse_args()
    allowed_types(args.allowed)
    if args.validate_config:
        raise SystemExit(0)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA GPU is required')
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    detected = validate(name, capability, args.allowed)
    print(json.dumps(dict(gpu=name, compute_capability=capability, detected_type=detected,
                          allowed_types=args.allowed, torch=torch.__version__, cuda=torch.version.cuda)), flush=True)
