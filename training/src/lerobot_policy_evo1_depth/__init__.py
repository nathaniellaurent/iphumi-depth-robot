from .configuration_evo1_depth import Evo1DepthConfig
from .modeling_evo1_depth import Evo1DepthPolicy
from .processor_evo1_depth import make_evo1_depth_pre_post_processors

# LeRobot imports installed plugins by their distribution name, and this repo installs as one distribution
# (lerobot_policy_evo1_depth): importing the pi0 plugin here registers the pi0_iphumi policy type as well.
import lerobot_policy_pi0_iphumi  # noqa: E402, F401
