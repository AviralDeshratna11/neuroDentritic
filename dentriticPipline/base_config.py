import sys
import os

# Add the parent directory to the system path so Python can find 'base_config'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import BaseConfig
class DendriticConfig(BaseConfig):
    EXPERIMENT_STAGE = "dendritic"

    # dendrite hyper-params (initial, later tuned by sweep)
    DENDRITE_CYCLE_LIMIT = 2
    DENDRITIC_DEPTH = 3
    PRUNING_RATE = 0.70       # target ~70–75% compression
    FREEZE_LAYERS = 8         # freeze first 8 / 12 ViT blocks

dendrite_config = DendriticConfig()
