PROCESSING_DATASET_ROOT = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/Datasets/zod/single_frames"

VERSION = 'full'

# "given_dataset_key": "our_dataset_mapped_key"
CLASS_WHITELIST = {
    'Pedestrian': 1,
    # 'Animal'
    # 'PoleObject'
    # 'TrafficBeacon'
    # 'TrafficGuide'
    # 'DynamicBarrier'
    # 'Unclear'
    'Vehicle_Car': 0,
    'Vehicle_Van': 0,
    'Vehicle_Truck': 3,
    'Vehicle_Bus': 4,
    'Vehicle_Trailer': 3,
    # 'Vehicle_TramTrain'
    'Vehicle_HeavyEquip': 3,
    'Vehicle_Emergency': 0,
    # 'Vehicle_Other'
    'VulnerableVehicle_Bicycle': 2,
    'VulnerableVehicle_Motorcycle': 2,
    # 'VulnerableVehicle_Stroller'
    # 'VulnerableVehicle_Wheelchair'
    'VulnerableVehicle_PersonalTransporter': 2,
    # 'VulnerableVehicle_NoRider'
    # 'VulnerableVehicle_Other'
    # 'TrafficSign_Front'
    # 'TrafficSign_Back'
    # 'TrafficSignal_Front'
    # 'TrafficSignal_Back'
}

SENSOR_HEIGHT = 2.01
# https://arxiv.org/pdf/2503.15087

SAMPLE_SIZE = None
TRAIN_RATIO = 0.8

LIDAR_DATASET_ROOT = "/media/dumbledore/Data/Group_project_UniversalRoadSide3DObjectDetector/datasets-mmdet/zod_gp"
