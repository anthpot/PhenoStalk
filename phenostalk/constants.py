"""Class definitions and image normalization shared by all modules."""
import numpy as np

CLASS_NAMES = ["background", "spike", "leaf", "internode", "node", "id_tag", "ruler", "color_card"]
NUM_CLASSES = len(CLASS_NAMES)
FOREGROUND_CLASSES = list(range(1, NUM_CLASSES))  # mIoU and mean Dice are averaged over these seven classes
SPIKE_CLASS, NODE_CLASS = 1, 4

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

# RGB colors for visualizing masks
PALETTE = np.array([
    [0, 0, 0],        # background
    [220, 50, 50],    # spike
    [50, 200, 50],    # leaf
    [50, 130, 220],   # internode
    [255, 255, 0],    # node
    [200, 200, 200],  # ID tag
    [255, 165, 0],    # ruler
    [180, 100, 255],  # color card
], np.uint8)
