import torch
from pykt.datasets.student_block_dataset import collate_student_blocks
from pykt.models.akt import _static_attention


def test_padding():
    blocks = [dict(attrs=torch.ones(n, 2, dtype=torch.long),
                   response=torch.ones(n, dtype=torch.long),
                   pid=torch.ones(n, dtype=torch.long),
                   loss_mask=torch.ones(n, dtype=torch.bool), uid=str(n)) for n in (2, 4)]
    batch = collate_student_blocks(blocks)
    assert batch['response'][0].tolist() == [1, 1, -1, -1]
    assert batch['loss_mask'].sum() == 6
    assert batch['valid_mask'].sum() == 6


def test_cached_masks():
    for n in (1, 3, 5):
        for window in (None, 1, 3, 128):
            for inclusive in (False, True):
                mask, distance = _static_attention(n, torch.device('cpu'), torch.float32, window, inclusive)
                for i in range(n):
                    for j in range(n):
                        expected = i-j >= (0 if inclusive else 1)
                        if window is not None:
                            expected &= i-j < window + (0 if inclusive else 1)
                        assert bool(mask[0, 0, i, j]) == expected
                        assert distance[0, 0, i, j] == abs(i-j)
