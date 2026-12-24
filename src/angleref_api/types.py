from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

Feature = Literal["eyes", "nose", "mouth", "ears"]


class ColorMode(str, Enum):
    """Available color modes for image classification."""

    ALL = "all"
    COLOR = "color"
    MONO = "mono"


class LightingMode(str, Enum):
    """Available lighting modes for image classification."""

    ALL = "all"
    DAYLIGHT = "daylight"
    ARTIFICIAL = "artificial"
    # these three need the site's extra lighting data, not supported yet
    DRAMATIC = "dramatic"
    MIDDLE = "middle"
    FLAT = "flat"


class PerspectiveMode(str, Enum):
    """Available camera-perspective modes for image classification."""

    ALL = "all"
    CLOSE = "close"
    NATURAL = "natural"
    FLAT = "flat"


class Ethnicity(str, Enum):
    """Supported subject ethnicity categories."""

    ALL = "all"
    WHITE = "white"
    BLACK = "black"
    LATINO = "latino"
    EAST_ASIAN = "east_asian"
    SOUTHEAST_ASIAN = "southeast_asian"
    SOUTH_ASIAN = "south_asian"
    MIDDLE_EASTERN = "middle_eastern"


@dataclass
class EulerAngle:
    """A three-axis Euler angle using Tait-Bryan names, in degrees."""

    # euler angle with tait-bryan names, in degrees
    yaw: float
    pitch: float
    roll: float


@dataclass
class Quaternion:
    """A four-component quaternion represented by x, y, z, and w values."""

    x: float; y: float
    z: float; w: float


@dataclass
class SubjectProperties:
    """Optional demographic and expressive properties of a subject."""

    # mood
    valence: float | None = None
    arousal: float | None = None

    # other
    dimorphism: float | None = None
    age: float | None = None
    ethnicity: Ethnicity | None = None


@dataclass
class ImageClassification:
    """Optional image-quality, style, and subject classification filters."""

    quality_score: float | None = None
    color_mode: ColorMode | None = None
    license_flag: bool | None = None
    perspective_mode: PerspectiveMode | None = None
    lighting_mode: LightingMode | None = None
    feature: int | None = None  # bitmask
    subject_properties: SubjectProperties = field(
        default_factory=SubjectProperties
    )


@dataclass
class SearchQuery:
    """Parameters for finding images matching a pose and optional filters.

    Attributes:
        pose: Target Euler angle for the search.
        auto_rotate: Whether matching images may be automatically rotated.
        limit: Maximum number of results to return.
        classification: Optional image and subject classification filters.
        feature: Optional facial feature to require.
        ethnicities: Allowed subject ethnicities; an empty set means any.
    """

    pose: EulerAngle
    auto_rotate: bool = False
    limit: int = 30
    classification: ImageClassification = field(
        default_factory=ImageClassification
    )
    feature: Feature | None = None                 # None = any
    ethnicities: frozenset[Ethnicity] = frozenset()  # empty = any

@dataclass
class FaceEntrySpecifics:
    face_id: str
    image_url: str
    thumbnail_url: str
    landing_url: str
    crop: dict[str, float]
    tags: list[str]
    attribution: dict
    license: dict
    detector_version: str
    is_monochrome: bool