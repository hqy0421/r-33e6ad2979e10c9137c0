import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from stagevocab.library import synthetic
from stagevocab.matching.alignment import (
    aligned_position, alignment, anchor_frames, map_index,
)
from stagevocab.motion import parse_clip
from stagevocab.web import make_server


def slow_motion(word, stretch=3):
    """A capture with more frames and slower cadence than the exemplar."""
    base = synthetic(word).record()["frames"]
    frames = []
    for index, frame in enumerate(base):
        if index == len(base) - 1:
            frames.append({"at": frame["at"] * stretch, "joints": frame["joints"]})
            continue
        nxt = base[index + 1]
        for step in range(stretch):
            ratio = step / stretch
            joints = {
                name: [a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio]
                for name, (a, b) in
                ((n, (frame["joints"][n], nxt["joints"][n])) for n in frame["joints"])
            }
            at = frame["at"] * stretch + (nxt["at"] - frame["at"]) * stretch * ratio
            frames.append({"at": round(at), "joints": joints})
    return parse_clip({"frames": frames})


class AlignmentTests(unittest.TestCase):
    def test_anchors_follow_phase_bounds_and_cover_both_ends(self):
        clip = synthetic("wing")
        anchors = anchor_frames(clip)
        self.assertEqual(anchors[0], 0)
        self.assertEqual(anchors[-1], len(clip.frames) - 1)
        self.assertEqual(len(anchors), 4)
        self.assertEqual(anchors, sorted(set(anchors)))

    def test_key_beats_pair_exactly_even_when_frame_counts_differ(self):
        slow = slow_motion("wing")
        reference = synthetic("wing")
        self.assertNotEqual(len(slow.frames), len(reference.frames))
        guide = alignment(slow, reference)
        self.assertEqual(len(guide["beats"]), 4)
        for beat, row in enumerate(guide["beats"]):
            self.assertEqual(row["source"]["frame"], guide["source_anchors"][beat])
            self.assertEqual(row["reference"]["frame"], guide["reference_anchors"][beat])
            self.assertEqual(row["source"]["at"], slow.frames[row["source"]["frame"]].at)
            self.assertEqual(row["reference"]["at"], reference.frames[row["reference"]["frame"]].at)
        # Slow-motion timestamps must be preserved, not retimed to the reference.
        self.assertGreater(guide["beats"][-1]["source"]["at"],
                           guide["beats"][-1]["reference"]["at"])

    def test_mapping_lands_on_the_paired_beat_and_interpolates_between(self):
        slow = slow_motion("wing")
        reference = synthetic("wing")
        guide = alignment(slow, reference)
        # Every source anchor maps exactly onto its paired reference beat.
        for left, right in zip(guide["source_anchors"], guide["reference_anchors"]):
            self.assertEqual(aligned_position(guide, "source", left), right)
            self.assertEqual(aligned_position(guide, "reference", right), left)
        # A frame between two beats stays inside the matching reference interval.
        mid = (guide["source_anchors"][1] + guide["source_anchors"][2]) // 2
        target = aligned_position(guide, "source", mid)
        self.assertTrue(guide["reference_anchors"][1] <= target <= guide["reference_anchors"][2])
        # Endpoints clamp to the last frame.
        self.assertEqual(aligned_position(guide, "source", len(slow.frames) - 1),
                         len(reference.frames) - 1)

    def test_different_action_ordering_keeps_distinct_original_positions(self):
        # Two vocabulary words share phase structure but place the main wrist
        # move in different phases; the anchor correspondence still points at
        # each clip's own original frames rather than a shared timeline.
        wing = synthetic("wing")
        marker = synthetic("marker")
        guide = alignment(wing, marker)
        stroke_source = next(row for row in guide["beats"] if row["label"] == "主动作起拍")
        self.assertNotEqual(wing.frames[stroke_source["source"]["frame"]].joint("right_wrist"),
                            marker.frames[stroke_source["reference"]["frame"]].joint("right_wrist"))
        self.assertEqual(stroke_source["source"]["frame"],
                         map_index(stroke_source["reference"]["frame"],
                                   guide["reference_anchors"], guide["source_anchors"]))

    def test_invalid_side_and_frame_are_rejected(self):
        guide = alignment(synthetic("wing"), synthetic("wing"))
        with self.assertRaisesRegex(ValueError, "对齐侧"):
            aligned_position(guide, "middle", 0)
        with self.assertRaisesRegex(ValueError, "定位帧"):
            aligned_position(guide, "source", guide["source_count"])


class AlignmentHTTPTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.server = make_server(Path(self.directory.name) / "align.sqlite3", "127.0.0.1", 0)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def stop(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def api(self, path, payload=None):
        args = {} if payload is None else {
            "data": json.dumps(payload).encode(),
            "headers": {"Content-Type": "application/json"},
        }
        with urlopen(Request(self.url + "/api" + path, **args), timeout=3) as response:
            return json.load(response)

    def test_inspect_and_alignment_routes_and_locate_roundtrip(self):
        clip_id = self.api("/demos/overlap")["id"]
        inspected = self.api("/clips/" + clip_id)
        self.assertIn("alignment", inspected)
        guide = self.api("/clips/" + clip_id + "/alignment?word=seed")
        self.assertEqual(len(guide["beats"]), 4)
        source_frame = guide["source_anchors"][2]
        located = self.api("/clips/" + clip_id + "/locate",
                           {"word_id": "seed", "side": "source", "frame": source_frame})
        self.assertEqual(located["frame"], guide["reference_anchors"][2])
        back = self.api("/clips/" + clip_id + "/locate",
                        {"word_id": "seed", "side": "reference", "frame": located["frame"]})
        self.assertEqual(back["frame"], source_frame)
        for bad in (
            {"word_id": "seed", "side": "source", "frame": -1},
            {"word_id": "seed", "side": "sideways", "frame": 0},
            {"word_id": "nope", "side": "source", "frame": 0},
        ):
            with self.assertRaises(HTTPError) as failure:
                self.api("/clips/" + clip_id + "/locate", bad)
            self.assertEqual(failure.exception.code, 400)

    def test_exercise_persists_alignment_and_restores_it(self):
        clip_id = self.api("/demos/overlap")["id"]
        review = self.api("/reviews", {"clip_id": clip_id, "word_id": "seed", "rationale": ""})
        exercise = self.api("/exercises", {"review_id": review["id"]})
        reopened = self.api("/exercises/" + str(exercise["id"]))
        self.assertIsNotNone(reopened["alignment"])
        self.assertEqual(reopened["answer_word"], "seed")
        self.assertEqual(len(reopened["alignment"]["beats"]), 4)
        # Reopening returns the same correspondence rather than recomputing drift.
        self.assertEqual(reopened["alignment"], self.api(
            "/exercises/" + str(exercise["id"]))["alignment"])
        self.assertEqual(reopened["alignment"]["source_count"],
                         len(self.api("/media/" + clip_id)["frames"]))


if __name__ == "__main__":
    unittest.main()
