from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

Feature = Literal["eyes", "nose", "mouth", "ears"]


class ColorMode(str, Enum):
    ALL = "all"
    COLOR = "color"
    MONO = "mono"


class LightingMode(str, Enum):
    ALL = "all"
    DAYLIGHT = "daylight"
    ARTIFICIAL = "artificial"
    # these three need the site's extra lighting data, not supported yet
    DRAMATIC = "dramatic"
    MIDDLE = "middle"
    FLAT = "flat"


class PerspectiveMode(str, Enum):
    ALL = "all"
    CLOSE = "close"
    NATURAL = "natural"
    FLAT = "flat"


class Ethnicity(str, Enum):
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
    # euler angle with tait-bryan names, in degrees
    yaw: float
    pitch: float
    roll: float


@dataclass
class Quartenion:
    x: float; y: float
    z: float; w: float


@dataclass
class SubjectProperties:
    # mood
    valence: float | None = None
    arousal: float | None = None

    # other
    dimorphism: float | None = None
    age: float | None = None
    ethnicity: Ethnicity | None = None


@dataclass
class ImageClassification:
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
    pose: EulerAngle
    auto_rotate: bool = False
    limit: int = 30
    classification: ImageClassification = field(
        default_factory=ImageClassification
    )
    feature: Feature | None = None                 # None = any
    ethnicities: frozenset[Ethnicity] = frozenset()  # empty = any