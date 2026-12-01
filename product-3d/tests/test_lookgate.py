"""No model gets in unlooked-at."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "scripts"))
import json, subprocess
from pathlib import Path
import cv2, numpy as np, lookgate

def made(tmp_path):
    m = tmp_path / "model.glb"; m.write_bytes(b"one"); d = tmp_path / "look"; d.mkdir(); cv2.imwrite(str(d / "look_cup.jpg"), np.zeros((4, 4, 3), np.uint8)); (d / "look.json").write_text(json.dumps(dict(model_sha256=lookgate.sha(m), parts=dict(cup={k: None for k in lookgate.ASK})))); return m
ALL = {k: [True, "clean all round"] for k in lookgate.ASK}
def test_unlooked_is_refused(tmp_path): m = tmp_path / "model.glb"; m.write_bytes(b"x"); assert lookgate.missing(m)
def test_unanswered_is_refused_and_answered_passes(tmp_path): m = made(tmp_path); assert len(lookgate.missing(m)) == len(lookgate.ASK) and lookgate.answer(m, {"*": ALL}) == []
def test_a_yes_with_nothing_written_is_refused(tmp_path): m = made(tmp_path); assert lookgate.answer(m, {"*": {**ALL, "under": [True, ""]}}) == ["cup: under not answered"]
def test_a_fault_seen_stops_it(tmp_path): m = made(tmp_path); r = lookgate.answer(m, {"*": {**ALL, "corners": [False, "left corner black"]}}); assert r == ["cup: corners found a fault: left corner black"]
def test_a_changed_model_must_be_looked_at_again(tmp_path): m = made(tmp_path); lookgate.answer(m, {"*": ALL}); m.write_bytes(b"two"); assert lookgate.missing(m) == ["the model changed after it was looked at"]
