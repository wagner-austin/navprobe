"""Portable real CPU MuJoCo integration test for Stage 4 kinematic witness replay.

Builds minimal inline MuJoCo XML scenes in tmp_path (zero staged assets, zero GPU) and invokes
the maintained navprobe_stage4.witness.compute_cpu_kinematic_witnesses under real mujoco 4.1.0
across multiple distinct poses and worlds, checking independently computed analytical geometry
and center-of-mass heights.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import textwrap


def test_stage4_cpu_kinematic_witnesses_real_mujoco_multi_pose(tmp_path: pathlib.Path) -> None:
    """Real CPU MuJoCo 4.1.0 mj_kinematics/mj_comPos matches analytical COM and geom-bottom heights across poses."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    scenes_root = tmp_path / "scenes_root"

    sharpa_xml = scenes_root / "scenes/mjw_v4_1_0/benchmarks/sharpa_wave/scene.xml"
    sharpa_xml.parent.mkdir(parents=True)
    sharpa_xml.write_text(
        textwrap.dedent("""\
            <mujoco model="minimal_sharpa_witness">
              <worldbody>
                <geom name="floor" type="plane" size="2 2 0.1" contype="1" conaffinity="1"/>
                <body name="hand" pos="0 0 0.20">
                  <joint name="hand_z" type="slide" axis="0 0 1"/>
                  <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
                  <geom name="hand_box" type="box" size="0.02 0.02 0.03" contype="1" conaffinity="1"/>
                </body>
                <body name="mug" pos="0.2 0 0.12">
                  <joint name="mug_z" type="slide" axis="0 0 1"/>
                  <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
                  <geom name="mug_sphere" type="sphere" size="0.04" contype="1" conaffinity="1"/>
                </body>
              </worldbody>
            </mujoco>
        """),
        encoding="utf-8",
    )

    g1_xml = scenes_root / "scenes/menagerie_526cc497/unitree_g1/scene_with_hands.xml"
    g1_xml.parent.mkdir(parents=True)
    g1_xml.write_text(
        textwrap.dedent("""\
            <mujoco model="minimal_g1_witness">
              <worldbody>
                <geom name="floor" type="plane" size="2 2 0.1" contype="1" conaffinity="1"/>
                <body name="pelvis" pos="0 0 0.50">
                  <joint name="pelvis_z" type="slide" axis="0 0 1"/>
                  <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
                  <geom name="pelvis_capsule" type="capsule" size="0.05 0.10" contype="1" conaffinity="1"/>
                </body>
              </worldbody>
            </mujoco>
        """),
        encoding="utf-8",
    )

    probe = textwrap.dedent("""\
        import pathlib
        import sys
        import mujoco
        import numpy as np
        from navprobe_stage4.witness import compute_cpu_kinematic_witnesses

        scenes_root = pathlib.Path(sys.argv[1])

        # 1. sharpa_wave: 3 distinct poses x 2 worlds (hand z0=0.20, half-h=0.03; mug z0=0.12, r=0.04)
        q_sharpa = np.array(
            [
                [[0.00, 0.00], [0.01, 0.02]],
                [[0.05, 0.10], [0.06, 0.12]],
                [[0.05, -0.10], [0.06, 0.15]],
            ],
            dtype=np.dtype("<f4"),
        )
        kin_s = compute_cpu_kinematic_witnesses(scenes_root, "sharpa_wave", q_sharpa)
        assert kin_s.body_com_z_kin.shape == (3, 2, 2)
        assert kin_s.min_moving_coll_geom_z_tw.shape == (3, 2)
        assert kin_s.mug_bottom_z_kin is not None and kin_s.mug_bottom_z_kin.shape == (3, 2)

        q64 = q_sharpa.astype(np.float64)
        exp_hand_com = 0.20 + q64[:, :, 0]
        exp_mug_com = 0.12 + q64[:, :, 1]
        exp_hand_bot = exp_hand_com - 0.03
        exp_mug_bot = exp_mug_com - 0.04
        exp_min_bot = np.minimum(exp_hand_bot, exp_mug_bot)

        np.testing.assert_allclose(kin_s.body_com_z_kin[:, :, 0], exp_hand_com, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(kin_s.body_com_z_kin[:, :, 1], exp_mug_com, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(kin_s.mug_bottom_z_kin, exp_mug_bot, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(kin_s.min_moving_coll_geom_z_tw, exp_min_bot, atol=1e-7, rtol=0.0)

        # Verify actual pose-to-geometry delta (would fail if mj_kinematics/mj_comPos were disconnected)
        assert abs(float(kin_s.mug_bottom_z_kin[1, 0] - kin_s.mug_bottom_z_kin[0, 0]) - 0.10) < 1e-6
        assert float(kin_s.mug_bottom_z_kin[2, 0]) < -0.015

        # 2. unitree_g1_with_hands: 2 distinct poses x 1 world (pelvis z0=0.50, capsule r=0.05 half-len=0.10 -> bottom=z-0.15)
        q_g1 = np.array([[[0.00]], [[0.25]]], dtype=np.dtype("<f4"))
        kin_g = compute_cpu_kinematic_witnesses(scenes_root, "unitree_g1_with_hands", q_g1)
        assert kin_g.mug_bottom_z_kin is None
        assert kin_g.body_com_z_kin.shape == (2, 1, 1)
        np.testing.assert_allclose(kin_g.body_com_z_kin[:, 0, 0], [0.50, 0.75], atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(kin_g.min_moving_coll_geom_z_tw[:, 0], [0.35, 0.60], atol=1e-7, rtol=0.0)

        # 3. Wrong qpos dimension fails closed
        try:
            compute_cpu_kinematic_witnesses(scenes_root, "unitree_g1_with_hands", np.zeros((2, 1, 3), dtype=np.dtype("<f4")))
            raise AssertionError("expected ValueError on qpos dim mismatch")
        except ValueError as exc:
            assert "qpos dim 3 != model nq 1" in str(exc)

        assert "warp" not in sys.modules and "mujoco_warp" not in sys.modules
        print("REAL_MUJOCO_WITNESS_OK", mujoco.__version__)
    """)

    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": f"{repo_root / 'stage4' / 'src'}:{repo_root / 'harness' / 'src'}",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    res = subprocess.run(
        [sys.executable, "-c", probe, str(scenes_root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout!r}\nstderr={res.stderr!r}"
    assert res.stdout.strip().startswith("REAL_MUJOCO_WITNESS_OK ")
