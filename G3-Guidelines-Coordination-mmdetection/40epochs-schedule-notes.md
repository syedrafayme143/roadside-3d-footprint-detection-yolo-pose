# MMDetection3D: `cyclic-40e.py` Schedule Notes
Author: Richard J.

## File Location
During training it noticed that after 40 epochs, gradient and loss values explodes, even after implementing all other corrections that have been faced for v2xradar mmdetection3d train.

It is set by default a cyclic schedule of 40 epochs, this file is not part of the customised train pipeline, and that is why this was not seen until last moment.
```
configs/_base_/schedules/cyclic-40e.py
```

[View on GitHub](https://github.com/open-mmlab/mmdetection3d/blob/main/configs/_base_/schedules/cyclic-40e.py)

---

## My understanding of this cycling learning rate

A cyclic learning rate + momentum schedule designed for **40-epoch training on the KITTI dataset**. The schedule runs in two phases:

| Phase | Epochs | LR | Momentum |
|---|---|---|---|
| Warm-up | 0 → 16 | `0.0018` → `0.018` | decreases to `0.85/0.95` |
| Cool-down | 16 → 40 | `0.018` → `~0` | increases to `1` |

Optimizer: **AdamW** (`lr=0.0018`, `betas=(0.95, 0.99)`, `weight_decay=0.01`)

---

## Why 40 Epochs?
After checking documentation and papers, it was found that the schedule originates from the training recipes of two landmark LiDAR detection papers:

- **SECOND** — Sparsely Embedded Convolutional Detection ([Yan et al., 2018](https://www.mdpi.com/1424-8220/18/10/3337))
- **PointPillars** — Fast Encoders for Object Detection from Point Clouds ([Lang et al., 2019](https://arxiv.org/abs/1812.05784))

Both established 40 epochs on KITTI as a standard training budget. MMDetection3D codifies this convention for reproducibility.

**Practical reasons for 40 epochs on KITTI:**
- KITTI is small (~7,500 training samples) — enough for convergence without overfitting
- The 16+24 warm-up/cool-down split was empirically tuned to this budget
- 40 epochs on 8 GPUs completes in a few hours — a practical community benchmark

---

## The RepeatDataset Nuance mentioned in one of the comments of the mentioned file

The config comment notes:

> *"Although the max_epochs is 40, this schedule is usually used with RepeatDataset with repeat ratio N, thus the actual max epoch number could be N×40."*

This means the scheduler's epoch count is decoupled from literal passes over raw data. A repeat factor of 2 means each "epoch" sees the dataset twice, effectively doubling data exposure without changing the LR schedule shape.

---

## How Many Samples Is 40 Epochs Good For?

So the concept of **total gradient steps** rather than raw epochs helped me understanding this 40 epoch cycling schedule:

```
total_steps = (num_samples × repeat_factor × num_epochs) / batch_size
```

KITTI baseline: `(7,500 × 2 × 40) / 48 ≈ 12,500 steps`

Keeping total steps in the ~10k–15k range should give similar convergence behaviour regardless of dataset size. This convergence was noticed while training also for 9k data samples from v2xradar
