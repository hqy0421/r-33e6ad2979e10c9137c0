"""Beat-level alignment between two clips of the same vocabulary item.

The two sides of a lesson do not share a timeline: a slow-motion capture and a
reference clip have different frame counts, timestamps, and even different
action ordering.  We therefore anchor the correspondence on the key beats of
the shared action vocabulary (the preparation, main-action and release phase
boundaries) and interpolate frame positions between consecutive beats.  Each
clip keeps its own timestamps, so playback still runs at the original speed.
"""

from stagevocab.motion import PHASES, phases


def anchor_frames(clip):
    """Key beat frame indexes: first frame and every phase boundary."""
    bounds = [part.start for part in phases(clip)]
    return [*bounds, len(clip.frames) - 1]


def locate(index, anchors):
    """Return the beat interval containing index and its local ratio."""
    for beat in range(len(anchors) - 1):
        left, right = anchors[beat], anchors[beat + 1]
        if index <= right:
            span = right - left
            ratio = 0.0 if span == 0 else (index - left) / span
            return beat, min(1.0, max(0.0, ratio))
    return len(anchors) - 2, 1.0


def map_index(index, source_anchors, target_anchors):
    """Locate the corresponding original frame on the other clip."""
    beat, ratio = locate(index, source_anchors)
    left, right = target_anchors[beat], target_anchors[beat + 1]
    return min(right, left + round((right - left) * ratio))


def beat_labels():
    return ("起点", *(f"{name}起拍" for name in PHASES[1:]), "收束")


def alignment(subject, reference):
    """Build the durable beat correspondence between two clips."""
    subject_anchors = anchor_frames(subject)
    reference_anchors = anchor_frames(reference)
    labels = beat_labels()
    beats = []
    for order, (left, right) in enumerate(zip(subject_anchors, reference_anchors)):
        beats.append({
            "label": labels[order],
            "source": {"frame": left, "at": subject.frames[left].at},
            "reference": {"frame": right, "at": reference.frames[right].at},
        })
    return {
        "beats": beats,
        "source_anchors": subject_anchors,
        "reference_anchors": reference_anchors,
        "source_count": len(subject.frames),
        "reference_count": len(reference.frames),
        "reference_clip_id": reference.identity,
    }


def aligned_position(alignment_data, side, index):
    """Map a frame on one side to the matching original frame on the other.

    ``side`` is the side the user clicked ("source" or "reference").
    """
    if side == "source":
        anchors = alignment_data["source_anchors"]
        other = alignment_data["reference_anchors"]
        limit = alignment_data["source_count"]
    elif side == "reference":
        anchors = alignment_data["reference_anchors"]
        other = alignment_data["source_anchors"]
        limit = alignment_data["reference_count"]
    else:
        raise ValueError("对齐侧须为 source 或 reference")
    if type(index) is not int or not 0 <= index < limit:
        raise ValueError("定位帧须来自当前短片")
    return map_index(index, anchors, other)
