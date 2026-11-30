"""The gravity model behind i2rt's feedforward torque, with the UMI end effector and a switchable payload.

i2rt adds  tau_ff = gravity_comp_factor * g(q)  to every motor command, where g(q) comes from a MuJoCo model of
the arm (``robot.kdl``, a MuJoCoKDL). Its own model ends in the stock linear_4310 gripper, so the UMI fingers,
the phone mount and the phone (0.33 kg) are missing and the PD has to hold them up from position error: sag.

``bridge/mjcf/yam_<variant>.xml`` is our UMI model (yam_console/umi_model.py) with every mesh and geom
stripped: bodies, joints and <inertial>s only, so it loads with MuJoCo alone in the VM. It is written on the Mac
by ``python -m yam_console.export_gravity_model``; regenerate it whenever a part's mass or the mount changes.

Two bodies in it are switchable at run time without reloading (``Payload`` below):
  iphone        the phone, on or off the mount, at its nominal mass or a weighed one
  held_object   a point mass at grasp_site (the fingertips' midpoint), 0 kg until something is held

Needs only mujoco and numpy, so both the bridge (VM) and the console (Mac) import it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "mjcf"
DEFAULT_VARIANT = "umi_phone_plate_20deg"
PHONE_BODY = "iphone"
OBJECT_BODY = "held_object"
MAX_OBJECT_KG = 1.5  # the linear_4310 gripper's rated payload is well under this; beyond it, refuse


def model_path(variant: str) -> Path:
    return MODELS_DIR / f"yam_{variant}.xml"


@dataclass
class PayloadState:
    phone_on: bool = True
    phone_kg: float = 0.0  # the mass used while the phone is on (the model's nominal one unless set)
    phone_nominal_kg: float = 0.0
    object_kg: float = 0.0

    def as_dict(self) -> dict:
        return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in asdict(self).items()}


class Payload:
    """Switch the phone and held-object masses of a MuJoCo model in place.

    Mass and rotational inertia are scaled together (same shape, same centre of mass), which is all g(q) and the
    mass matrix read. Bodies the model lacks are ignored, so this also works on the console's full models.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._nominal = {}
        for name in (PHONE_BODY, OBJECT_BODY):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                self._nominal[name] = (bid, float(model.body_mass[bid]), model.body_inertia[bid].copy())
        nominal = self._nominal.get(PHONE_BODY, (0, 0.0, None))[1]
        self.state = PayloadState(phone_on=True, phone_kg=nominal, phone_nominal_kg=nominal, object_kg=0.0)

    @property
    def has_phone(self) -> bool:
        return PHONE_BODY in self._nominal

    @property
    def has_object(self) -> bool:
        return OBJECT_BODY in self._nominal

    def set(self, phone_on: Optional[bool] = None, phone_kg: Optional[float] = None,
            object_kg: Optional[float] = None) -> PayloadState:
        """Change any of the three; None leaves it. phone_kg <= 0 restores the nominal phone mass."""
        s = self.state
        if phone_on is not None:
            s.phone_on = bool(phone_on)
        if phone_kg is not None:
            s.phone_kg = float(phone_kg) if float(phone_kg) > 0 else s.phone_nominal_kg
            if not 0.05 <= s.phone_kg <= 0.5:
                raise ValueError(f"phone mass {s.phone_kg:.3f} kg is not a phone's")
        if object_kg is not None:
            if not 0.0 <= float(object_kg) <= MAX_OBJECT_KG:
                raise ValueError(f"held object mass must be 0..{MAX_OBJECT_KG} kg")
            s.object_kg = float(object_kg)
        self._write(PHONE_BODY, s.phone_kg if s.phone_on else 0.0)
        self._write(OBJECT_BODY, s.object_kg)
        return s

    def _write(self, name: str, mass: float) -> None:
        if name not in self._nominal:
            return
        bid, m0, inertia0 = self._nominal[name]
        if name == OBJECT_BODY:
            # A point mass: no rotational inertia worth modelling, and none in the export.
            self.model.body_mass[bid] = mass
            return
        self.model.body_mass[bid] = mass
        self.model.body_inertia[bid] = inertia0 * (mass / m0 if m0 > 0 else 0.0)


def load_kdl(variant: str = DEFAULT_VARIANT):
    """i2rt's MuJoCoKDL on our exported model, ready to assign to ``robot.kdl``."""
    from i2rt.utils.mujoco_utils import MuJoCoKDL

    path = model_path(variant)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m yam_console.export_gravity_model` on the Mac "
                                "and sync")
    return MuJoCoKDL(str(path))


def gravity(model: mujoco.MjModel, q: np.ndarray, data: Optional[mujoco.MjData] = None) -> np.ndarray:
    """g(q) for the first len(q) joints, as i2rt computes it (mj_inverse at zero speed and acceleration)."""
    data = data or mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[: len(q)] = q
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    mujoco.mj_inverse(model, data)
    return data.qfrc_inverse[: len(q)].copy()
