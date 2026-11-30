"""Write the bridge's gravity model: our UMI arm model with the meshes stripped (see bridge/gravity_model.py).

    .venv-i2rt/bin/python -m yam_console.export_gravity_model                 # umi_phone_plate_20deg
    .venv-i2rt/bin/python -m yam_console.export_gravity_model --variant umi_phone_clamp_20deg

The bridge runs in the VM with i2rt's venv, which has MuJoCo but not trimesh, the URDFs or the CAD files that
umi_model.py needs to weigh and place the printed parts. So the masses, centres of mass and inertias are worked
out here, once, and written as plain <inertial>s. The export is checked against the full model before it is
written: g(q) must agree to 1e-3 N.m over random poses. Re-run it (then sync) after changing a part's mass.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from yam_console import kinematics_core as kc
from yam_console import umi_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))
import gravity_model as gm  # noqa: E402

TOLERANCE_NM = 1e-3


def strip(xml_path: str) -> ET.Element:
    """Bodies, joints, sites, inertials and equality constraints: everything g(q) reads, nothing it doesn't."""
    root = ET.parse(xml_path).getroot()
    for tag in ("asset", "contact"):
        for el in root.findall(tag):
            root.remove(el)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == "geom":
                parent.remove(child)
    compiler = root.find("compiler")
    if compiler is not None:
        for attr in ("meshdir", "assetdir", "texturedir"):
            compiler.attrib.pop(attr, None)
    return root


def add_held_object(root: ET.Element, full: mujoco.MjModel) -> None:
    """A switchable point mass at grasp_site, on the body grasp_site rides on."""
    sid = mujoco.mj_name2id(full, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
    host_name = full.body(full.site_bodyid[sid]).name
    host = next(b for b in root.iter("body") if b.get("name") == host_name)
    body = ET.SubElement(host, "body", {"name": gm.OBJECT_BODY, "pos": " ".join(f"{x:.6g}" for x in full.site_pos[sid])})
    ET.SubElement(body, "inertial", {"pos": "0 0 0", "mass": "1e-9", "diaginertia": "1e-12 1e-12 1e-12"})


def export(variant: str, out: Path) -> dict:
    arm = kc.load_arm(end_effector=variant)
    arm.set_opening(0.0)  # i2rt leaves the finger slides at qpos 0; match it for the check
    full = arm.model
    root = strip(arm.xml_path)
    add_held_object(root, full)
    text = ET.tostring(root, encoding="unicode")
    lite = mujoco.MjModel.from_xml_string(text)

    # Same g(q) as the full model (held object at 0 kg), at i2rt's finger position, over the joint range.
    # Contacts and joint limits off on both, as i2rt's MuJoCoKDL does: otherwise the full model's finger geoms
    # touching at qpos 0 add contact forces that g(q) does not have.
    off = int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
    saved = full.opt.disableflags
    full.opt.disableflags |= off
    lite.opt.disableflags |= off
    rng = np.random.default_rng(0)
    data_full, data_lite = mujoco.MjData(full), mujoco.MjData(lite)
    worst = 0.0
    try:
        for _ in range(200):
            q = rng.uniform(arm.lower, arm.upper)
            worst = max(worst, float(np.abs(gm.gravity(full, q, data_full) - gm.gravity(lite, q, data_lite)).max()))
    finally:
        full.opt.disableflags = saved
        lite.opt.disableflags &= ~off
    if worst > TOLERANCE_NM:
        raise SystemExit(f"export differs from the full model by {worst:.2e} N.m; not written")

    phone = gm.Payload(lite)
    lines = [f"  {p.name:28s} {float(p.mass_kg) * 1e3:6.1f} g  on {p.body:12s} {p.source}" for p in arm.added_parts]
    header = (f"\n  Gravity model for the YAM bridge: {umi_model.VARIANTS[variant][0]} ({variant}).\n"
              f"  Written by `python -m yam_console.export_gravity_model`; do not edit by hand.\n"
              f"  Meshes stripped; matches the full model's g(q) to {worst:.1e} N.m.\n"
              f"  Total mass {lite.body_mass.sum():.3f} kg; phone {phone.state.phone_nominal_kg * 1e3:.0f} g "
              f"(switchable, body '{gm.PHONE_BODY}'); held object body '{gm.OBJECT_BODY}' at grasp_site.\n"
              f"  Parts added to i2rt's stock model:\n" + "\n".join(lines) + "\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    out.write_text(f"<!--{header}-->\n" + ET.tostring(root, encoding="unicode") + "\n")
    return {"path": str(out), "max_diff_nm": worst, "total_kg": float(lite.body_mass.sum()),
            "phone_kg": phone.state.phone_nominal_kg}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default=gm.DEFAULT_VARIANT, choices=[v for v, (_, u) in umi_model.VARIANTS.items() if u])
    a = p.parse_args()
    r = export(a.variant, gm.model_path(a.variant))
    print(f"wrote {r['path']}: {r['total_kg']:.3f} kg, phone {r['phone_kg'] * 1e3:.0f} g, "
          f"g(q) within {r['max_diff_nm']:.1e} N.m of the full model")


if __name__ == "__main__":
    main()
