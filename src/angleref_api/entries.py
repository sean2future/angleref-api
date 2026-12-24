from __future__ import annotations

import requests
import logging
from dataclasses import dataclass
from io import BytesIO
from PIL import Image

from .types import *

BASE_URL = "https://angleref.com"

def fetch(endpoint: str) -> requests.Response:
    """
    Fetches BASE_URL + endpoint.
    Returns the response.
    """
    # this function is really simple for now
    # it's useful if in the future it needs to add headers
    response = requests.get(BASE_URL + endpoint)

    return response

@dataclass
class FaceEntry:
    id: str
    bucket: str
    offset: int
    angle: EulerAngle
    quartenion: Quartenion
    classification: ImageClassification

    def get_specifics(self):
        bucket = get_bucket(self.bucket)

        if "faces" not in bucket:
            raise ValueError(f"Received bucket without \"face\" key. Keys in the received bucket: {bucket.keys()}")

        faces = bucket["faces"]

        if not isinstance(faces, list):
            raise ValueError(f"Bucket has invalid \"face\" key. Expected <list>, got {type(faces)}")

        if len(faces) <= self.offset:
            raise ValueError(f"List too small. Bucket and/or entry's offset are invalid. Tried index {self.offset} in list of length {len(faces)}")

        found = faces[self.offset]

        return found

    def download_image(self):
        logging.debug(f"Downloading image from FaceEntry {self.id}.")

        specifics = self.get_specifics()

        response = requests.get(specifics.get("imageUrl"))
        response.raise_for_status()

        logging.debug("Request succeeded. Opening and returning image in-memory.")

        return Image.open(BytesIO(response.content))

    def download_thumbnail(self):
        logging.debug(f"Downloading thumbnail from FaceEntry {self.id}.")
        specifics = self.get_specifics()
        
        response = requests.get(specifics.get("thumbnailUrl"))
        response.raise_for_status()

        logging.debug("Request succeeded. Opening image in-memory and cropping thumbnail.")

        image = Image.open(BytesIO(response.content))

        w, h = image.size

        crop_parameters = specifics.get("crop")

        left, right = crop_parameters.get("x") * w, crop_parameters.get("y") * h
        square_length = crop_parameters.get("size") * w

        cropped_image = image.crop((
            left,
            right,
            left + square_length,
            right + square_length
        ))

        return cropped_image

def get_bucket(bucket: str) -> dict:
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
        quartenion=Quartenion(*raw[6:10]),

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
    response = fetch("/catalog/steep-pitch-full-live/index.json").json()

    raw_entries = response.get("entries", [])

    entries = [_struct_entry(raw) for raw in raw_entries]

    return entries

ENTRIES = get_entries()

