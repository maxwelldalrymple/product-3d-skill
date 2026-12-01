"""Every fault has a model broken that way on purpose: its check must find it, and the good models must stay quiet."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "scripts"))
import subprocess
from pathlib import Path
import numpy as np, pytest, hunt

@pytest.fixture(scope="session")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("broken"); r = subprocess.run(["blender", "-b", "-P", str(Path(__file__).parent / "broken.py"), "--", str(d)], capture_output=True, text=True); assert "Traceback" not in r.stdout + r.stderr, (r.stdout + r.stderr)[-1500:]; return d

HOLES = dict(hole_in_one_wall="open_edges inside_seen", pinhole="open_edges", missing_floor="open_edges", split_seam="open_edges", flipped_faces="flipped", inside_out="inside_out inside_seen", tunnel_through="tunnels", lid_gap="leak floats", clear_patch="clear_cm2")
REST = dict(dark_slits="shading", streaky_flat="uneven_pct", needle_kink="needles", flicker_two_parts="flicker", flicker_itself="flicker", crumb="crumbs", floating_part="floats", colour_step_at_join="seam_cm", smeared_print="smear_cm2", mirrored_print="mirror_cm2", thick_clear_wall="ghost")
ALLOW = dict(streaky_flat=dict(tunnels=dict(plate=1)), good_plate_with_its_hole=dict(tunnels=dict(plate=1)), flicker_two_parts=dict(tunnels=dict(sleeve=1)), thick_clear_wall=dict(tunnels=dict(print=1)))

@pytest.mark.parametrize("name", [*HOLES, *REST])
def test_the_broken_model_is_caught(models, tmp_path, name):
    got = {x["kind"] for x in hunt.faults(models / f"{name}.glb", tmp_path, ALLOW.get(name))}; want = set({**HOLES, **REST}[name].split()); assert want <= got, (want, got)
@pytest.mark.parametrize("name", ["good_cup", "good_cup_and_lid", "good_can", "good_plate", "good_plate_with_its_hole"])
def test_a_good_model_is_quiet(models, tmp_path, name): assert hunt.faults(models / f"{name}.glb", tmp_path, ALLOW.get(name)) == []
def test_a_hole_the_product_really_has_must_be_there(models, tmp_path): assert "missing_tunnels" in {x["kind"] for x in hunt.faults(models / "good_plate.glb", tmp_path, dict(tunnels=dict(plate=1)))}
def test_the_old_hunt_misses_a_hole_in_one_wall_and_the_new_one_does_not(models, tmp_path):
    import json; subprocess.run(["blender", "-b", "-P", str(hunt.HERE / "blender_hunt.py"), "--", str(models / "hole_in_one_wall.glb"), str(tmp_path)], check=True, capture_output=True); import cv2; V = json.loads((tmp_path / "views.json").read_text())["views"]; assert not any(hunt.spots(cv2.imread(str(tmp_path / f)), 1) for f in V if "el0" in f)
    assert hunt.faults(models / "hole_in_one_wall.glb", tmp_path / "n")
