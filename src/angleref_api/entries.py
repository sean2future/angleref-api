from __future__ import annotations

import requests
import logging
from dataclasses import dataclass
from io import BytesIO
from PIL import Image

from .types import *

logger = logging.getLogger(__name__)
BASE_URL = "https://angleref.com"

TIMEOUT = (5, 30)  # (connect, read) in seconds

def fetch(endpoint: str) -> requests.Response:
    """
    Fetches BASE_URL + endpoint.
    Returns the response.
    """
    response = requests.get(BASE_URL + endpoint, timeout=TIMEOUT)
    response.raise_for_status()

    return response

@dataclass
class FaceEntry:
    id: str
    bucket: str
    offset: int
    angle: EulerAngle
    quartenion: Quaternion
    classification: ImageClassification

    def _struct_specifics(self, specifics: dict):
        return FaceEntrySpecifics(
            specifics["faceId"],
            specifics["imageUrl"],
            specifics["thumbnailUrl"],
            specifics["landingUrl"],
            specifics["crop"],
            specifics["tags"],
            specifics["attribution"],
            specifics["license"],
            specifics["detectorVersion"],
            specifics["isMonochrome"]
        )

    def get_specifics(self):
        """Fetch the detailed metadata dictionary for this face entry from its bucket.

        Returns:
            The entry's metadata dictionary from the bucket's ``faces`` list,
            containing fields such as ``imageUrl``, ``thumbnailUrl``, and ``crop``.

        Raises:
            ValueError: If the bucket cannot be loaded, lacks a valid ``faces``
                list, or ``self.offset`` is out of range.
        """
        bucket = get_bucket(self.bucket)

        if "faces" not in bucket:
            raise ValueError(f"Received bucket without \"face\" key. Keys in the received bucket: {bucket.keys()}")

        faces = bucket["faces"]

        if not isinstance(faces, list):
            raise ValueError(f"Bucket has invalid \"face\" key. Expected <list>, got {type(faces)}")

        if len(faces) <= self.offset:
            raise ValueError(f"List too small. Bucket and/or entry's offset are invalid. Tried index {self.offset} in list of length {len(faces)}")

        found = faces[self.offset]

        return self._struct_specifics(found)

    def download_image(self):
        """Download and open the full-resolution image for this face entry.

        Returns:
            A :class:`PIL.Image.Image` instance loaded in memory.

        Raises:
            ValueError: If the entry's bucket metadata cannot be retrieved.
            requests.HTTPError: If downloading the image fails.
        """
        logger.debug(f"Downloading image from FaceEntry {self.id}.")

        specifics = self.get_specifics()

        response = requests.get(specifics.image_url)
        response.raise_for_status()

        logger.debug("Request succeeded. Opening and returning image in-memory.")

        return Image.open(BytesIO(response.content))

    def download_thumbnail(self):
        """Download, crop, and open the square thumbnail image for this face entry.

        Uses the normalized ``crop`` coordinates (``x``, ``y``, ``size``) from
        :meth:`get_specifics` to crop the downloaded thumbnail image.

        Returns:
            The cropped :class:`PIL.Image.Image` thumbnail.

        Raises:
            ValueError: If the entry's bucket metadata cannot be retrieved.
            requests.HTTPError: If downloading the thumbnail fails.
        """
        logger.debug(f"Downloading thumbnail from FaceEntry {self.id}.")
        specifics = self.get_specifics()
        
        response = requests.get(specifics.thumbnail_url)
        response.raise_for_status()

        logger.debug("Request succeeded. Opening image in-memory and cropping thumbnail.")

        image = Image.open(BytesIO(response.content))

        w, h = image.size

        crop_parameters = specifics.crop

        left, top = crop_parameters["x"] * w, crop_parameters["y"]* h
        square_length = crop_parameters["size"] * w

        cropped_image = image.crop((
            left,
            top,
            left + square_length,
            top + square_length
        ))

        return cropped_image

def get_bucket(bucket: str) -> dict:
    """Fetch and parse the JSON data for a catalog bucket.

    Args:
        bucket: Identifier of the bucket to retrieve.

    Returns:
        The parsed JSON payload for the bucket.

    Raises:
        ValueError: If the response does not have an ``application/json``
            content type (for example, when the bucket is missing or the
            endpoint is outdated).
    """
    response = fetch(f"/catalog/steep-pitch-full-live/buckets/{bucket}.json")

    content_type = response.headers.get("Content-Type", "")

    if "application/json" not in content_type:
        raise ValueError(f"Bucket not found or current endpoint is malformed/outdated. Bucket: {bucket}")

    return response.json()

def _struct_entry(raw: list) -> FaceEntry:
    if len(raw) != 21:
        raise ValueError(f"Expected 21 values, received {len(raw)}")

    def build(enumclass: type, map: dict, value):
        if value is None:
            return None

        if value not in map:
            raise ValueError(f"Received unexpected value for {enumclass.__name__}: {value}")

        return enumclass(map[value])

    MAP_COLOR = {
        0: "color",
        1: "mono"
    }
    MAP_PRSPV = {
        0: "close",
        1: "natural",
        2: "flat"
    }
    MAP_LIGHT = {
        0: "daylight",
        1: "artificial"
    }
    
    MAP_ETHNC = {
        0: "white",
        1: "black",
        2: "latino",
        3: "east_asian",
        4: "southeast_asian",
        5: "south_asian",
        6: "middle_eastern"
    }

    color_mode = build(ColorMode, MAP_COLOR, raw[11])
    perspective_mode = build(PerspectiveMode, MAP_PRSPV, raw[13])
    lighting_mode = build(LightingMode, MAP_LIGHT, raw[14])
    ethnicity = build(Ethnicity, MAP_ETHNC, raw[20])

    return FaceEntry(
        id=raw[0],
        bucket=raw[1],
        offset=raw[2],

        angle=EulerAngle(*raw[3:6]),
        quartenion=Quaternion(*raw[6:10]),

        classification=ImageClassification(
            quality_score=raw[10],
            color_mode=color_mode,
            license_flag=bool(raw[12]),
            perspective_mode=perspective_mode,
            lighting_mode=lighting_mode,
            feature=raw[15],

            subject_properties=SubjectProperties(*raw[16:20], ethnicity=ethnicity),
        ),
    )

def get_entries():
    """Fetch and parse all face entries from the remote catalog index.

    Returns:
        A list of :class:`FaceEntry` objects built from the catalog index.
    """
    response = fetch("/catalog/steep-pitch-full-live/index.json").json()

    raw_entries = response.get("entries", [])

    entries = [_struct_entry(raw) for raw in raw_entries]

    return entries

