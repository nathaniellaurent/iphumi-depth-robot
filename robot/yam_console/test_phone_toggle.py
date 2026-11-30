""""Phone on mount" in the Arm tab: hides the phone on the solid arm and the ghost, and takes its mass out of the
console's model (the Control section's "needs" and the Dynamics tab)."""

import numpy as np
import pytest

from yam_console import kinematics_core as kc
from yam_console.explorer import Explorer

Q = np.radians([0, 57.3, 68.8, 0, 0, 0])


@pytest.fixture(scope="module")
def ex():
    e = Explorer(end_effector="umi_phone_plate_20deg", port=8098, telemetry_port=11598)
    e._measured = lambda: np.r_[e.q, 0.5]  # as if connected, so the ghost is drawn too
    yield e
    e.server.stop()
    e.hub.close()


def _toggle(ex, on: bool) -> None:
    ex.g_phone.value = on  # fires on_update on viser's thread pool, which queues "phone"
    ex._handle_event(ex.events.get(timeout=2))
    ex._draw_scene()


def _phone(handles, ex):
    return [h.visible for g, h in handles if g in ex._phone_geoms]


def _rest(handles, ex):
    return all(h.visible for g, h in handles if g not in ex._phone_geoms)


def test_phone_geoms_found(ex):
    names = {ex.arm.model.geom(g).name for g in ex._phone_geoms}
    assert names == {"iphone_body", "iphone_camera_bump"}


def test_toggle_hides_the_phone_on_both_arms_and_its_mass(ex):
    ex._draw_scene()
    with_phone = kc.gravity_torques(ex.arm, Q)
    assert all(_phone(ex._geoms, ex)) and all(_phone(ex._ghost, ex))
    _toggle(ex, False)
    assert not any(_phone(ex._geoms, ex)) and not any(_phone(ex._ghost, ex))
    assert _rest(ex._geoms, ex) and _rest(ex._ghost, ex)
    without = kc.gravity_torques(ex.arm, Q)
    assert with_phone[2] - without[2] > 0.5  # the elbow no longer holds the phone
    ex._add_robot_meshes()  # a theme or end-effector change rebuilds the meshes: still hidden
    ex._draw_scene()
    assert not any(_phone(ex._geoms, ex)) and not any(_phone(ex._ghost, ex))
    _toggle(ex, True)
    assert all(_phone(ex._geoms, ex)) and all(_phone(ex._ghost, ex))
    np.testing.assert_allclose(kc.gravity_torques(ex.arm, Q), with_phone, atol=1e-9)
