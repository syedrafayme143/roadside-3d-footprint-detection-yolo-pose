# PointPillars config for merged universal infrastructure LiDAR dataset
# Dataset root: universal-dataset_gp
# Covers a large outdoor range: X[-60,144] Y[-102,102] Z[-0.5,4.0]  (ground-plane annotations)
# 5 classes: Car, Truck, Cyclist, Pedestrian, Bus
# GPU: 24 GB VRAM
#
# ── Fixes applied ────────────────────────────────────────────────────────────
#
# FIX-1  Ghost-box at x≈-51, y≈-41, z≈-38 (l≈540, w≈530)
#   Root cause: one Car anchor decoded to a position well below the valid
#   Z range. DeltaXYZWLHRBBoxCoder does NOT clip decoded centres/sizes, so a
#   regression head that never converged is free to predict arbitrary offsets.
#   Fix: post_center_range filters any decoded box centre outside the range.
#   Set 2 m wider on XY and 2.5 m wider on Z than point_cloud_range.
#
# FIX-2  Truck massively over-predicted (≈378 preds vs 1 GT)
#   Root cause A: anchor Z mismatch → Truck head never sees positive anchors.
#   Root cause B: size mismatch → regressor shrinks large Truck anchor to fit
#   small objects; class branch still fires.
#   Fix A: anchor Z heights updated to match ground-plane annotation centroids.
#   Fix B: Truck IoU thresholds raised to reject small-object matches.
#   Fix C: score_thr=0.15, nms_thr=0.25 to merge duplicates and cut FP flood.
#
# FIX-3  NMS threshold 0.01 keeps too many boxes
#   Standard BEV-NMS for PointPillars on large scenes is 0.2–0.5.
#   Fix: nms_thr=0.25.
#
# FIX-4  Cyclist / Pedestrian never detected
#   Ghost Car box (FIX-1) suppressed everything with BEV IoU > 0.01.
#   Fix: post_center_range (FIX-1) removes ghost, unblocking small classes.
#
# FIX-5  Metric overflow (RuntimeWarning: overflow in multiply)
#   Ghost box dimensions (l≈630, w≈605) caused float32 overflow in BEV IoU.
#   Fix: clamp l/w at 200 m + use float64 in v2xradar_metric.py.
#
# FIX-6  Training schedule: cyclic-20e → cyclic-40e, max_epochs=40
#   cyclic-40e scheduler ends at epoch 40; training past that without
#   overriding the scheduler causes gradient explosion from epoch 41.
#   Fix: max_epochs=40 to match the schedule exactly.
#
# FIX-7  Z range updated for ground-plane annotations
#   Old range [-10, 1] was sensor-relative. All annotations are now
#   ground-plane-relative: Z[-0.5, 4.0], voxel Z span = 4.5 m.
#   Anchor Z heights updated accordingly (see anchor_generator below).
#   post_center_range Z updated to [-3.0, 6.5] (2.5 m margins).
#
# ──────────────────────────────────────────────────────────────────────────────

_base_ = [
    '../_base_/schedules/cyclic-40e.py',   # FIX-6: was cyclic-20e
    '../_base_/default_runtime.py',
]

custom_imports = dict(
    imports=['mmdet3d.datasets.d12_v2xradar_dataset',
             'mmdet3d.evaluation.metrics.universal_dataset_metric'],
    allow_failed_imports=False,
)

dataset_type = 'v2xradarLiDARDataset'

# FIX-7: updated to universal-dataset_gp path
data_root = (
    '/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector'
    '/datasets-mmdet/universal-dataset_gp/'
)

CLASS_NAMES = ['Car', 'Truck', 'Cyclist', 'Pedestrian', 'Bus']

# Derived from annotation stats across merged datasets.
# Grid: 640×640; each cell = 0.32 m.
# FIX-7: Z range updated to ground-plane-relative [-0.5, 4.0]
point_cloud_range = [-60.16, -102.72, -0.5, 144.64, 102.08, 4.0]

# FIX-7: Z span = 4.0 - (-0.5) = 4.5 m  (was 11.0 for sensor-relative range)
voxel_size = [0.32, 0.32, 4.5]
grid_size  = [640, 640, 1]

input_modality = dict(use_lidar=True, use_camera=False)
backend_args   = None

# FIX-7: anchor Z heights set to ground-plane annotation centroid estimates.
# After regenerating PKL files run the Z-centroid check:
#   import pickle, numpy as np
#   d = pickle.load(open('.../universal-dataset_infos_train.pkl','rb'))
#   zs = [inst['bbox_3d'][2] for f in d['data_list'] for inst in f['instances']]
#   print(np.percentile(zs, [5, 50, 95]))
# and fine-tune the per-class Z values below to match real medians.
anchor_generator = dict(
    type='AlignedAnchor3DRangeGenerator',
    ranges=[
        [-60.16, -102.72, 0.50, 144.64, 102.08, 0.50],   # Car
        [-60.16, -102.72, 0.50, 144.64, 102.08, 0.50],   # Truck
        [-60.16, -102.72, 0.80, 144.64, 102.08, 0.80],   # Cyclist
        [-60.16, -102.72, 1.00, 144.64, 102.08, 1.00],   # Pedestrian
        [-60.16, -102.72, 0.50, 144.64, 102.08, 0.50],   # Bus
    ],
    sizes=[
        [4.20, 1.76, 1.55],   # Car
        [7.50, 2.65, 3.80],   # Truck
        [1.76, 0.70, 1.65],   # Cyclist
        [0.60, 0.60, 1.70],   # Pedestrian
        [12.0, 3.00, 3.80],   # Bus
    ],
    rotations=[0, 1.5707963],
    reshape_out=False,
)

model = dict(
    type='VoxelNet',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=64,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(80000, 100000),
        ),
    ),
    voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
        legacy=False,
    ),
    middle_encoder=dict(
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[grid_size[1], grid_size[0]],
    ),
    backbone=dict(
        type='SECOND',
        in_channels=64,
        out_channels=[64, 128, 256],
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False),
    ),
    neck=dict(
        type='SECONDFPN',
        in_channels=[64, 128, 256],
        out_channels=[128, 128, 128],
        upsample_strides=[1, 2, 4],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=False,
    ),
    bbox_head=dict(
        type='Anchor3DHead',
        num_classes=5,
        in_channels=384,
        feat_channels=384,
        use_direction_classifier=True,
        assign_per_class=True,
        anchor_generator=anchor_generator,
        diff_rad_by_sin=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0,
        ),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss', beta=1.0, loss_weight=2.0),
        loss_dir=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=False, loss_weight=0.2),
    ),
    train_cfg=dict(
        assigner=[
            dict(  # Car
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.60, neg_iou_thr=0.45, min_pos_iou=0.45,
                ignore_iof_thr=-1,
            ),
            dict(  # Truck — raised thresholds to reject small-object matches (FIX-2)
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.60, neg_iou_thr=0.45, min_pos_iou=0.45,
                ignore_iof_thr=-1,
            ),
            dict(  # Cyclist
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.50, neg_iou_thr=0.35, min_pos_iou=0.35,
                ignore_iof_thr=-1,
            ),
            dict(  # Pedestrian
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.50, neg_iou_thr=0.35, min_pos_iou=0.35,
                ignore_iof_thr=-1,
            ),
            dict(  # Bus
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.55, neg_iou_thr=0.40, min_pos_iou=0.40,
                ignore_iof_thr=-1,
            ),
        ],
        allowed_border=0,
        pos_weight=-1,
        debug=False,
    ),
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=False,
        # FIX-3: was 0.01 — standard BEV-NMS threshold for large scenes.
        nms_thr=0.25,
        # FIX-2c: slightly raised score threshold to cut FP flood.
        score_thr=0.15,
        min_bbox_size=0,
        nms_pre=4096,
        max_num=500,
        # FIX-1 + FIX-7: reject decoded boxes outside this range.
        # XY: 2 m wider than point_cloud_range.
        # Z:  2.5 m wider — [-3.0, 6.5] for ground-plane range [-0.5, 4.0].
        post_center_range=[-62.16, -104.72, -3.0, 146.64, 104.08, 6.5],
    ),
)

# ── Data pipeline ──────────────────────────────────────────────────────────────
db_sampler = dict(
    data_root=data_root,
    info_path=data_root + 'universal-dataset_dbinfos_train.pkl',
    rate=1.0,
    prepare=dict(
        filter_by_difficulty=[-1],
        filter_by_min_points=dict(
            Car=1, Truck=1, Cyclist=1, Pedestrian=1, Bus=1,
        ),
    ),
    classes=CLASS_NAMES,
    sample_groups=dict(
        Car=15, Truck=10, Cyclist=10, Pedestrian=15, Bus=5,
    ),
    points_loader=dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args,
    ),
    backend_args=backend_args,
)

train_pipeline = [
    dict(type='LoadPointsFromFile',
         coord_type='LIDAR', load_dim=4, use_dim=4,
         backend_args=backend_args),
    dict(type='LoadAnnotations3D',
         with_bbox_3d=True, with_label_3d=True),
    dict(type='ObjectSample',
         db_sampler=db_sampler, use_ground_plane=False),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(type='GlobalRotScaleTrans',
         rot_range=[-0.3925, 0.3925],
         scale_ratio_range=[0.95, 1.05],
         translation_std=[0.5, 0.5, 0.5]),
    dict(type='PointsRangeFilter',
         point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter',
         point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(type='Pack3DDetInputs',
         keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'],
         meta_keys=['sample_idx', 'sample_id', 'lidar_path',
                    'num_pts_feats', 'box_type_3d', 'input_meta']),
]

test_pipeline = [
    dict(type='LoadPointsFromFile',
         coord_type='LIDAR', load_dim=4, use_dim=4,
         backend_args=backend_args),
    dict(type='PointsRangeFilter',
         point_cloud_range=point_cloud_range),
    dict(type='Pack3DDetInputs',
         keys=['points'],
         meta_keys=['sample_idx', 'sample_id', 'lidar_path',
                    'num_pts_feats', 'box_type_3d', 'input_meta']),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='universal-dataset_infos_train.pkl',
        pipeline=train_pipeline,
        modality=input_modality,
        test_mode=False,
        metainfo=dict(classes=CLASS_NAMES),
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='universal-dataset_infos_val.pkl',
        pipeline=test_pipeline,
        modality=input_modality,
        test_mode=True,
        metainfo=dict(classes=CLASS_NAMES),
        backend_args=backend_args,
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='UniversalDatasetMetric',
    ann_file=data_root + 'universal-dataset_infos_val.pkl',
)
test_evaluator = val_evaluator

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.95, 0.99),
                   weight_decay=0.01),
    clip_grad=dict(max_norm=10, norm_type=2),
)

# FIX-6: max_epochs=40 matches cyclic-40e scheduler exactly
train_cfg    = dict(by_epoch=True, max_epochs=40, val_interval=2)
val_cfg      = dict()
test_cfg     = dict()

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=2),
    logger=dict(type='LoggerHook', interval=50),
)

visualizer = dict(
    type='Det3DLocalVisualizer',
    vis_backends=[dict(type='LocalVisBackend')],
    name='visualizer')

find_unused_parameters = True