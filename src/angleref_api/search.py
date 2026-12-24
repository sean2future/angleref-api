# TODO: implement tags to search

import math
import logging
from dataclasses import dataclass

from .types import *
from .entries import FaceEntry, get_entries

logger = logging.getLogger(__name__)
ENTRIES = get_entries()

MAX_DISTANCE = math.sin(math.radians(30) / 2) ** 2   # distance = sin^2(angle / 2)
TIE_BUCKET = 0.0025
TOLERANCES = ((30, 8), (45, 12), (60, 16))           # (expression, age); first is exact
MIN_EXACT, NEAREST_CAP = 12, 30
FEATURE_BITS: dict[Feature, int] = {"eyes": 1, "nose": 2, "mouth": 4, "ears": 8}
SLIDERS = ("valence", "arousal", "dimorphism", "age")

@dataclass
class SearchResult:
    entry: FaceEntry
    error_degrees: float
    rotation_degrees: float
    flipped: bool
    nearest: bool

def euler_to_quat(a: EulerAngle) -> tuple[float, float, float, float]:
    """(x, y, z, w). q = pitch(X) * yaw(Y) * roll(Z), as in the site's Lc()."""
    y, p, r = (math.radians(v) / 2 for v in (a.yaw, a.pitch, a.roll))
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    return (sp * cy * cr + cp * sy * sr,
            cp * sy * cr - sp * cy * sr,
            cp * cy * sr + sp * sy * cr,
            cp * cy * cr - sp * sy * sr)


def pose_error(target, q: Quaternion, auto_rotate: bool) -> tuple[float, float]:
    """Returns (error_degrees, image_rotation_degrees)."""
    x, y, z, w = target
    norm = math.hypot(q.x, q.y, q.z, q.w)
    # w and z components of target * conjugate(entry)
    dw = (w * q.w + x * q.x + y * q.y + z * q.z) / norm
    dz = (z * q.w - w * q.z - x * q.y + y * q.x) / norm
    if dw < 0:  # q and -q are the same rotation
        dw, dz = -dw, -dz

    if not auto_rotate:
        return math.degrees(2 * math.acos(min(1.0, dw))), 0.0

    # Best possible in-plane rotation is factored out of the error
    error = 2 * math.acos(min(1.0, math.hypot(dw, dz)))
    return math.degrees(error), math.degrees(2 * math.atan2(dz, dw))


def best_pose(target, e: FaceEntry, auto_rotate: bool) -> tuple[float, float, bool]:
    """(distance, rotation_degrees, flipped), trying the photo and its mirror image."""
    mirrored = Quaternion(*euler_to_quat(EulerAngle(-e.angle.yaw, e.angle.pitch, -e.angle.roll)))
    results = []
    for q, flipped in ((e.quartenion, False), (mirrored, True)):
        error, rotation = pose_error(target, q, auto_rotate)
        results.append((math.sin(math.radians(error) / 2) ** 2, rotation, flipped))
    return min(results, key=lambda r: r[0])   # unflipped wins a tie


def _passes(e: FaceEntry, query: SearchQuery) -> bool:
    c = e.classification
    want = query.classification
    if want.color_mode not in (None, "all"):
        if (c.color_mode == "mono") != (want.color_mode == "mono"):
            return False
    if want.perspective_mode not in (None, "all") and c.perspective_mode != want.perspective_mode:
        return False
    if want.lighting_mode not in (None, "all"):
        if want.lighting_mode not in ("daylight", "artificial"):
            raise NotImplementedError("dramatic/middle/flat need the site's extra lighting data")
        if c.lighting_mode != want.lighting_mode:
            return False
    if query.feature is not None:
        if c.feature is None or not c.feature & FEATURE_BITS[query.feature]:
            return False
    # Not filters on the site; only applied if you set them
    if want.license_flag is not None and c.license_flag != want.license_flag:
        return False
    if want.quality_score is not None and (c.quality_score or 0) < want.quality_score:
        return False
    return True


def _expression_ok(e: FaceEntry, want: SubjectProperties,
                   ethnicities: frozenset[Ethnicity],
                   tolerance: tuple[int, int]) -> bool:
    # tolerance: tuple with the expression tolerance and age tolerance
    
    if abs((e.angle.yaw + 180) % 360 - 180) > 90:   # facing away: the site skips this filter
        return True
    
    have = e.classification.subject_properties

    # checks if query accepts all ethnicities
    # if ethnicities is empty, it treats it as ALL
    # if NOT, remove if ethnicity is not accepted
    if Ethnicity.ALL not in ethnicities and \
        ((ethnicities) and (have.ethnicity not in ethnicities)):
        
        return False
    
    expression_tolerance, age_tolerance = tolerance
    for name in SLIDERS:
        wanted, value = getattr(want, name), getattr(have, name)
        limit = age_tolerance if name == "age" else expression_tolerance
        if wanted is not None and (value is None or abs(value - wanted) > limit):
            return False
    return True


def search(query: SearchQuery) -> list[SearchResult]:
    """Search the face-entry catalog for entries matching the requested pose and filters.

    The search has two stages:

    1. A pose and classification pass selects entries within 30 degrees of the
       requested pose and applies color, perspective, lighting, feature, license,
       and quality filters. When in-plane rotation correction is enabled, the
       nearest pose may include the entry's rotation needed to align it.
    2. Subject-property filters are applied to those candidates. Entries that
       match the exact subject tolerances are returned as exact matches. If fewer
       than 12 exact matches exist, progressively wider tolerances are used to
       add at most 30 nearest matches.

    Exact matches are always ranked and returned before nearest matches. Subject
    filters for ethnicity and all of the valence, arousal, dimorphism, and age
    sliders are ignored for entries facing away from the camera. The result limit
    is clamped to at least 1 and no more than the catalog size.

    Args:
        query: The pose, classification, subject-property, ethnicity, feature,
            and result-limit values to use for the search.

    Returns:
        A ranked list of :class:`SearchResult` objects. Each result includes the
        face entry, pose error in degrees, required image rotation, whether the
        mirrored pose was used, and whether it is a nearest-match fallback.
    """

    want = query.classification
    target = euler_to_quat(query.pose)

    logger.debug(f"Searching {len(ENTRIES)} entries.")

    pool = []
    for e in ENTRIES:
        if not _passes(e, query):
            continue
        distance, rotation, flipped = best_pose(target, e, query.auto_rotate)
        if distance <= MAX_DISTANCE:
            pool.append((e, distance, rotation, flipped))

    pool.sort(key=lambda r: (math.floor(r[1] / TIE_BUCKET + 0.5),
                             -(r[0].classification.quality_score or 0),
                             abs(r[2]), r[0].id))

    subject = want.subject_properties
    matches = [r for r in pool if _expression_ok(r[0], subject, query.ethnicities, TOLERANCES[0])]
    nearest = []
    if len(matches) < MIN_EXACT:      # widen the sliders in two steps
        seen = {r[0].id for r in matches}
        for tolerance in TOLERANCES[1:]:
            if len(matches) + len(nearest) >= NEAREST_CAP:
                break
            added = [r for r in pool if r[0].id not in seen
                     and _expression_ok(r[0], subject, query.ethnicities, tolerance)]
            seen.update(r[0].id for r in added)
            nearest += added
        nearest = nearest[:max(0, NEAREST_CAP - len(matches))]

    ranked = [(r, False) for r in matches] + [(r, True) for r in nearest]
    limit = min(max(query.limit or 30, 1), len(ENTRIES))

    logger.debug(f"Found {len(ranked)} results. ({len(matches)} matches and {len(nearest)} nearest)")
    return [SearchResult(e, math.degrees(2 * math.asin(math.sqrt(min(1.0, d)))), rot, flip, near)
            for (e, d, rot, flip), near in ranked[:limit]]