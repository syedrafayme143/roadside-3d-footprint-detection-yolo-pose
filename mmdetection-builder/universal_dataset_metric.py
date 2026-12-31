"""
universal_dataset_metric.py

BEV-IoU based 3D detection metric for the universal infrastructure dataset.

Key fixes vs original v2xradar_metric:
  1. bev_iou: clamp box l/w to 200 m before area computation so malformed
     ghost-box predictions don't trigger float32 overflow or corrupt IoU.
  2. bev_iou: cast to float64 for area/union maths.
  3. compute_ap: guard against empty precision array so NaN is never
     silently treated as 0.
  4. Diagnostic block guarded behind V2XRADAR_DIAG=1 env-var.

Place at:
    mmdet3d/evaluation/metrics/universal_dataset_metric.py
"""

import os
import pickle
from typing import Dict, List, Optional

import numpy as np
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmdet3d.registry import METRICS
from mmdet3d.structures import LiDARInstance3DBoxes

# Maximum plausible object dimension (m). Any decoded box larger than
# this is a degenerate prediction and must not dominate the IoU matrix.
_MAX_BOX_DIM = 200.0


def bev_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Axis-aligned BEV IoU between two sets of boxes.

    Args:
        boxes_a: (N, 7) float32  [cx, cy, cz, l, w, h, yaw]
        boxes_b: (M, 7) float32

    Returns:
        iou: (N, M) float64
    """

    def aabb(boxes: np.ndarray) -> np.ndarray:
        """Return (K, 4) axis-aligned bounding boxes [x1, y1, x2, y2]."""
        cx = boxes[:, 0].astype(np.float64)
        cy = boxes[:, 1].astype(np.float64)
        l  = np.clip(boxes[:, 3], 0.0, _MAX_BOX_DIM).astype(np.float64)
        w  = np.clip(boxes[:, 4], 0.0, _MAX_BOX_DIM).astype(np.float64)
        return np.stack([cx - l / 2, cy - w / 2,
                         cx + l / 2, cy + w / 2], axis=1)  # (K, 4) float64

    aa = aabb(boxes_a)  # (N, 4)
    ab = aabb(boxes_b)  # (M, 4)

    # Intersection
    ix1 = np.maximum(aa[:, None, 0], ab[None, :, 0])
    iy1 = np.maximum(aa[:, None, 1], ab[None, :, 1])
    ix2 = np.minimum(aa[:, None, 2], ab[None, :, 2])
    iy2 = np.minimum(aa[:, None, 3], ab[None, :, 3])
    inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)  # (N,M)

    area_a = (aa[:, 2] - aa[:, 0]) * (aa[:, 3] - aa[:, 1])  # (N,)
    area_b = (ab[:, 2] - ab[:, 0]) * (ab[:, 3] - ab[:, 1])  # (M,)
    union  = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """11-point interpolated AP (PASCAL VOC style)."""
    ap = 0.0
    for thr in np.linspace(0, 1, 11):
        mask = recalls >= thr
        if mask.any():
            ap += float(precisions[mask].max())
    return ap / 11.0


@METRICS.register_module()
class UniversalDatasetMetric(BaseMetric):
    """BEV-IoU based 3D detection metric for the universal infrastructure dataset.

    Args:
        ann_file (str): Path to the val/test pkl (wrapped dict format).
        classes (list): Class names.
        iou_thr (float): BEV IoU threshold for a true positive.
        prefix (str): Prefix for logged metric keys.
    """

    def __init__(self,
                 ann_file: str,
                 classes: List[str] = ('Car', 'Truck', 'Cyclist',
                                       'Pedestrian', 'Bus'),
                 iou_thr: float = 0.5,
                 prefix: Optional[str] = None,
                 **kwargs):
        super().__init__(prefix=prefix, **kwargs)
        self.ann_file  = ann_file
        self.classes   = list(classes)
        self.iou_thr   = iou_thr
        self._gt_annos: Optional[List[dict]] = None

    # ------------------------------------------------------------------
    def _load_gt_annos(self) -> List[dict]:
        if self._gt_annos is not None:
            return self._gt_annos
        with open(self.ann_file, 'rb') as f:
            raw = pickle.load(f)
        annos = raw.get('data_list', raw.get('infos', [])) \
            if isinstance(raw, dict) else raw
        self._gt_annos = annos
        return annos

    # ------------------------------------------------------------------
    def process(self, data_batch, data_samples):
        for data_sample in data_samples:
            if hasattr(data_sample, 'pred_instances_3d'):
                pred        = data_sample.pred_instances_3d
                pred_boxes  = pred.bboxes_3d.tensor.cpu().numpy()
                pred_scores = pred.scores_3d.cpu().numpy()
                pred_labels = pred.labels_3d.cpu().numpy()
            else:
                pred        = data_sample['pred_instances_3d']
                pred_boxes  = pred['bboxes_3d'].tensor.cpu().numpy()
                pred_scores = pred['scores_3d'].cpu().numpy()
                pred_labels = pred['labels_3d'].cpu().numpy()

            if hasattr(data_sample, 'metainfo'):
                meta = data_sample.metainfo
            elif isinstance(data_sample, dict) and 'metainfo' in data_sample:
                meta = data_sample['metainfo']
            else:
                meta = data_sample

            sample_idx = meta.get('sample_idx', len(self.results))
            sample_id  = str(meta.get('sample_id', sample_idx))

            self.results.append(dict(
                sample_idx=int(sample_idx) if str(sample_idx).isdigit()
                           else len(self.results),
                sample_id=sample_id,
                pred_boxes=pred_boxes,
                pred_scores=pred_scores,
                pred_labels=pred_labels,
            ))

    # ------------------------------------------------------------------
    def _gt_for_sample(self, anno: dict):
        if 'instances' in anno:
            instances = anno['instances']
            if not instances:
                return (np.zeros((0, 7), dtype=np.float32),
                        np.zeros((0,),  dtype=np.int64))
            boxes  = np.array([i['bbox_3d']       for i in instances],
                              dtype=np.float32)
            labels = np.array([i['bbox_label_3d'] for i in instances],
                              dtype=np.int64)
            return boxes, labels
        if 'gt_boxes' in anno:
            boxes  = np.array(anno['gt_boxes'], dtype=np.float32)
            labels = np.array(
                [self.classes.index(n) if n in self.classes else -1
                 for n in anno['gt_names']], dtype=np.int64)
            return boxes, labels
        raise KeyError(
            f"Cannot extract GT from annotation keys: {list(anno.keys())}")

    # ------------------------------------------------------------------
    def _maybe_print_diag(self, results, gt_annos, logger):
        """Print diagnostic info when UNIVERSAL_DATASET_DIAG=1 env-var is set."""
        if os.environ.get('UNIVERSAL_DATASET_DIAG', '0') != '1':
            return
        for _i, _res in enumerate(results[:3]):
            _sid  = _res['sample_id']
            _sidx = _res['sample_idx']
            _pb   = _res['pred_boxes']
            _ps   = _res['pred_scores']
            _pl   = _res['pred_labels']
            _anno  = gt_annos[_sidx] if _sidx < len(gt_annos) else {}
            _insts = _anno.get('instances', [])
            _gb = np.array([x['bbox_3d']       for x in _insts],
                           dtype=np.float32) if _insts else np.zeros((0, 7))
            _gl = np.array([x['bbox_label_3d'] for x in _insts],
                           dtype=np.int64) if _insts else np.zeros((0,), dtype=np.int64)
            print(f"\n[DIAG {_i}] sid={_sid}  n_pred={len(_pb)}  n_gt={len(_gb)}",
                  flush=True)
            print("  GT boxes:", flush=True)
            for _j, (_b, _l) in enumerate(zip(_gb, _gl)):
                _cn = self.classes[_l] if _l < len(self.classes) else f"cls{_l}"
                print(f"    gt[{_j}] {_cn:12s} "
                      f"x={_b[0]:8.2f} y={_b[1]:8.2f} z={_b[2]:6.2f} "
                      f"l={_b[3]:5.2f} w={_b[4]:5.2f} h={_b[5]:5.2f} "
                      f"yaw={_b[6]:6.3f}", flush=True)
            if len(_pb):
                _ord = np.argsort(-_ps)[:5]
                print("  Top-5 preds:", flush=True)
                for _j in _ord:
                    _b  = _pb[_j]
                    _cn = (self.classes[_pl[_j]]
                           if _pl[_j] < len(self.classes) else f"cls{_pl[_j]}")
                    print(f"    pd[{_j}] {_cn:12s} score={_ps[_j]:.3f} "
                          f"x={_b[0]:8.2f} y={_b[1]:8.2f} z={_b[2]:6.2f} "
                          f"l={_b[3]:5.2f} w={_b[4]:5.2f} h={_b[5]:5.2f} "
                          f"yaw={_b[6]:6.3f}", flush=True)
                print("  Min XY dist pred->GT per class:", flush=True)
                for _ci, _cn in enumerate(self.classes):
                    _gtc = _gb[_gl == _ci]
                    _pdc = _pb[_pl == _ci]
                    if not len(_gtc) or not len(_pdc):
                        continue
                    _d = np.sqrt(
                        (_pdc[:, 0:1] - _gtc[None, :, 0]) ** 2 +
                        (_pdc[:, 1:2] - _gtc[None, :, 1]) ** 2).min()
                    print(f"    {_cn:12s} min_dist={_d:.2f}m  "
                          f"n_pred={len(_pdc)} n_gt={len(_gtc)}", flush=True)
            else:
                print("  (no predictions)", flush=True)

    # ------------------------------------------------------------------
    def compute_metrics(self, results: List[dict]) -> Dict[str, float]:
        logger   = MMLogger.get_current_instance()
        gt_annos = self._load_gt_annos()

        self._maybe_print_diag(results, gt_annos, logger)

        cls_tp     = {c: [] for c in self.classes}
        cls_fp     = {c: [] for c in self.classes}
        cls_scores = {c: [] for c in self.classes}
        cls_ngt    = {c: 0  for c in self.classes}

        for res in results:
            pb, ps, pl = (res['pred_boxes'],
                          res['pred_scores'],
                          res['pred_labels'])

            idx = res['sample_idx']
            if idx >= len(gt_annos):
                logger.warning(
                    f'sample_idx {idx} out of range (len={len(gt_annos)}); '
                    f'skipping sample.')
                continue
            gb, gl = self._gt_for_sample(gt_annos[idx])

            for ci, cname in enumerate(self.classes):
                gt_mask   = gl == ci
                pred_mask = pl == ci
                gt_c   = gb[gt_mask]
                pred_c = pb[pred_mask]
                sc_c   = ps[pred_mask]
                cls_ngt[cname] += int(gt_mask.sum())

                if pred_c.shape[0] == 0:
                    continue
                if gt_c.shape[0] == 0:
                    cls_fp[cname].extend([1] * pred_c.shape[0])
                    cls_tp[cname].extend([0] * pred_c.shape[0])
                    cls_scores[cname].extend(sc_c.tolist())
                    continue

                iou = bev_iou(pred_c, gt_c)  # (Np, Ng) float64
                matched_gt = set()
                order = np.argsort(-sc_c)
                tp_arr, fp_arr = [], []
                for pi in order:
                    best_iou = -1.0
                    best_gi  = -1
                    for gi in range(gt_c.shape[0]):
                        if gi in matched_gt:
                            continue
                        if iou[pi, gi] > best_iou:
                            best_iou = iou[pi, gi]
                            best_gi  = gi
                    if best_iou >= self.iou_thr:
                        tp_arr.append(1); fp_arr.append(0)
                        matched_gt.add(best_gi)
                    else:
                        tp_arr.append(0); fp_arr.append(1)

                cls_tp[cname].extend(tp_arr)
                cls_fp[cname].extend(fp_arr)
                cls_scores[cname].extend(sc_c[order].tolist())

        metrics = {}
        aps     = []
        for cname in self.classes:
            ngt = cls_ngt[cname]
            if ngt == 0 or not cls_scores[cname]:
                ap = float('nan')
            else:
                order      = np.argsort(-np.array(cls_scores[cname]))
                tp_cum     = np.cumsum(np.array(cls_tp[cname])[order])
                fp_cum     = np.cumsum(np.array(cls_fp[cname])[order])
                recalls    = tp_cum / ngt
                precisions = tp_cum / (tp_cum + fp_cum + 1e-6)
                ap         = compute_ap(recalls, precisions)
                aps.append(ap)
            metrics[f'{cname}_AP{int(self.iou_thr * 100)}'] = \
                round(float(ap) * 100, 2) if np.isfinite(ap) else float('nan')
            logger.info(
                f'  {cname:12s}  AP@{self.iou_thr:.2f} = '
                f'{ap * 100:.2f}%  (GT: {ngt})')

        metrics['mAP'] = (round(float(np.mean(aps)) * 100, 2)
                          if aps else float('nan'))
        logger.info(f'  mAP = {metrics["mAP"]:.2f}%')
        return metrics