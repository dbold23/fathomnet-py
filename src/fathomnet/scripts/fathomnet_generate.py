"""
fathomnet-generate: Generate a dataset from FathomNet localizations.
"""

import argparse
import datetime
import logging
import os
from dataclasses import dataclass
from shutil import copyfileobj
from typing import Iterable, List, Optional

import progressbar
import requests
import yaml
from coco_lib.common import Image as COCOImage
from coco_lib.common import Info as COCOInfo
from coco_lib.common import License as COCOLicense
from coco_lib.objectdetection import (
    ObjectDetectionAnnotation,
    ObjectDetectionCategory,
    ObjectDetectionDataset,
)

import json

from ..api import darwincore, images, licenses, taxa, worms
from ..dto import AImageDTO, GeoImageConstraints


@dataclass
class Arguments:
    """Parsed command-line arguments"""

    output: str
    concepts: List[str]
    base_constraints: GeoImageConstraints
    include_all: bool
    format: str
    img_dir: str
    license: Optional[List[str]] = None
    skip_unlicensed: bool = False


def comma_list(s: str) -> List[str]:
    """Parse a comma-separated list of strings"""
    return s.split(",")


def lowercase_str(s: str) -> str:
    """Convert a string to lowercase"""
    return s.lower()


def find_images_paged(
    constraints: GeoImageConstraints, page_size: int = 100
) -> Iterable[AImageDTO]:
    """Find images for a given constraints object, paginating requests at a given size"""
    offset = 0
    while True:
        constraints_page = constraints.model_copy(
            update={"limit": page_size, "offset": offset}
        )
        images_page = images.find(constraints_page)

        for image in images_page:
            yield image

        if len(images_page) < page_size:
            break
        offset += page_size


def generate_constraints(
    concepts: List[str], base_constraints: GeoImageConstraints
) -> Iterable[GeoImageConstraints]:
    """Generate GeoImageConstraints instances for a list of concepts from a base set of constraints"""
    for concept in concepts:
        yield base_constraints.model_copy(update={"concept": concept})


# ---------------------------------------------------------------------------
# Licensing
#
# This script used to stamp one hardcoded licence -- name "FathomNet", pointing at a URL that 404s
# -- onto every image of every export, regardless of what the rows said. A researcher could not
# tell a CC0 slice from a CC-BY-NC one, and 51% of the FathomNet corpus is CC-BY-NC-ND, which
# permits no derivative at all.
#
# There are two independent axes and neither can be derived from the other:
#   the IMAGE licence      governs the pixels
#   the ANNOTATION licence governs one contribution, and several under one image may differ
# ---------------------------------------------------------------------------

UNRECORDED = "(no license recorded)"

# The no-derivatives family. Held as data rather than inlined at the one call site because the
# distinction it draws is the single largest fact about the corpus: 51% of FathomNet images are
# CC-BY-NC-ND, so for most exports this is the ordinary case and not an edge one.
#
# What this is NOT: a judgement about whether training a model on these images is permitted. That
# is a legal question this tool has no standing to answer, and the warning below deliberately
# restates the licence rather than drawing a conclusion from it. --img-download copies bytes
# verbatim (copyfileobj, no re-encode), which is reproduction rather than modification; what an ND
# licence always forbids is distributing a MODIFIED copy, and CC-BY-NC-ND forbids commercial use
# besides. Only the user knows which they are about to do, so the tool's job is to make sure they
# know the constraints exist.
_NO_DERIVATIVES = ("CC-BY-ND", "CC-BY-NC-ND")

# Fallback URLs for the SPDX ids FathomNet uses, so a dataset can be read without a network call.
# Consulted only when the server's own catalog is unavailable; the catalog always wins.
_SPDX_URLS = {
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-NC": "https://creativecommons.org/licenses/by-nc/4.0/",
    "CC-BY-NC-SA": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "CC-BY-ND": "https://creativecommons.org/licenses/by-nd/4.0/",
    "CC-BY-NC-ND": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
}


def license_catalog() -> dict:
    """SPDX id -> (name, url), from the server when it can say and the table above when it cannot."""
    try:
        return {
            entry.spdxId: (entry.name, entry.url) for entry in licenses.find_all()
        }
    except Exception:  # noqa: BLE001 - an export must not fail because a lookup did
        return {spdx: (spdx, url) for spdx, url in _SPDX_URLS.items()}


def enforce_licenses(ims: List[AImageDTO], skip_unlicensed: bool) -> List[AImageDTO]:
    """Refuse to describe data whose terms are unknown.

    The rule is that an image with no recorded licence does not enter a dataset, because writing it
    means either inventing terms or shipping a file that cannot state them. Both are worse than a
    smaller dataset.

    The subtlety is that "unlicensed" and "this server cannot say" look identical from here -- both
    arrive as ``imageLicense is None``. They call for opposite responses, so this asks the server
    which it is. A deployment predating granular licensing has no /licenses endpoint; refusing
    there would break every export for every user of it while fixing nothing, since there is no
    licence to be had. So that case WARNS, loudly and by name, and continues.
    """
    if not licenses.supported():
        logging.warning(
            "This FathomNet server does not record licenses (no /licenses endpoint), so the "
            "dataset cannot state the terms of anything in it. Every image will be marked "
            "'%s'. Check the terms at https://www.fathomnet.org/datause before "
            "redistributing or training on this data.",
            UNRECORDED,
        )
        return ims

    unlicensed = [im for im in ims if not im.imageLicense]
    if not unlicensed:
        return ims

    sample = ", ".join(im.uuid for im in unlicensed[:5] if im.uuid)
    more = "" if len(unlicensed) <= 5 else " (and {} more)".format(len(unlicensed) - 5)
    if not skip_unlicensed:
        logging.error(
            "%d of %d images record no license, so their terms cannot be stated: %s%s\n"
            "Refusing to write a dataset that would have to invent them. Ask the contributor to "
            "set a license, narrow the slice with --license, or pass --skip-unlicensed to leave "
            "these images out.",
            len(unlicensed), len(ims), sample, more,
        )
        exit(1)

    logging.warning(
        "Skipping %d of %d images that record no license: %s%s",
        len(unlicensed), len(ims), sample, more,
    )
    return [im for im in ims if im.imageLicense]


def filter_by_license(ims: List[AImageDTO], allowed: List[str]) -> List[AImageDTO]:
    """Keep only images whose IMAGE license is in ``allowed``.

    Client-side on purpose. GeoImageConstraints has no license property, and the server's
    constraints DTO silently drops unknown ones -- a server-side filter would render a flag that
    looks like it works and returns the unfiltered corpus.
    """
    allowed_set = {spdx.strip() for spdx in allowed if spdx.strip()}
    kept = [im for im in ims if im.imageLicense in allowed_set]
    logging.info(
        "License filter %s: kept %d of %d images",
        sorted(allowed_set), len(kept), len(ims),
    )
    return kept


def write_license_report(ims: List[AImageDTO], output_dir: str) -> bool:
    """Write licenses.json: the per-annotation terms, and a count per license.

    This exists because COCO has nowhere to put a per-annotation license. Its ``licenses`` list is
    keyed from ``images[].license`` and its annotation object has no license field at all; adding
    one is not possible through coco_lib either, whose Dataset declares
    ``annotations: List[ObjectDetectionAnnotation]``, so pydantic serialises by the declared type
    and strips any subclass field. Rather than reach back into the JSON that library just wrote,
    the per-annotation axis goes in a sidecar -- written for every format, so it is one place to
    look regardless of how the dataset was exported.

    It accounts for the annotations the export actually contains: boxes as the writers export
    them (a box the server materialized from an exported outline is excluded here exactly as
    exclude_derived_boxes excludes it there), plus every point and outline, whose terms would
    otherwise appear nowhere but geometry.json.
    """
    per_image = {}
    counts = {}
    for image in ims:
        entries = []
        for box in exclude_derived_boxes(image):
            spdx = box.annotationLicense or UNRECORDED
            counts[spdx] = counts.get(spdx, 0) + 1
            entries.append(
                {"uuid": box.uuid, "concept": box.concept, "license": spdx,
                 "type": "boundingBox"}
            )
        for point in image.points or []:
            spdx = point.annotationLicense or UNRECORDED
            counts[spdx] = counts.get(spdx, 0) + 1
            entries.append(
                {"uuid": point.uuid, "concept": point.concept, "license": spdx,
                 "type": "point"}
            )
        for mask in image.rleMasks or []:
            spdx = mask.annotationLicense or UNRECORDED
            counts[spdx] = counts.get(spdx, 0) + 1
            entries.append(
                {"uuid": mask.uuid, "concept": mask.concept, "license": spdx,
                 "type": "rleMask"}
            )
        per_image[image.uuid] = {
            "imageLicense": image.imageLicense or UNRECORDED,
            # The terms a NEW annotation on this image would inherit. Recorded because it explains
            # why a given annotation carries what it carries.
            "annotationLicenseDefault": image.annotationLicense or UNRECORDED,
            "annotations": entries,
        }

    # The ND slice, counted on the IMAGE axis because that is the axis that governs the pixels a
    # user is about to modify. Counted from the same rows the report describes rather than from a
    # corpus-wide figure, so it states what is in THIS export.
    no_deriv = [im for im in ims if im.imageLicense in _NO_DERIVATIVES]

    report = {
        "note": (
            "Per-annotation licenses, covering the bounding boxes, points, and segmentation "
            "outlines this export contains; boxes the server derived from an exported outline "
            "are excluded, exactly as the dataset writers exclude them. COCO cannot express "
            "these: its licenses list is keyed from images[].license and its annotation object "
            "has no license field. The most restrictive license present governs practical use "
            "of the whole dataset."
        ),
        "annotationLicenseCounts": counts,
        "images": per_image,
    }

    if no_deriv:
        nd_counts = {}
        for im in no_deriv:
            nd_counts[im.imageLicense] = nd_counts.get(im.imageLicense, 0) + 1
        report["noDerivatives"] = {
            "imageCount": len(no_deriv),
            "ofTotal": len(ims),
            "byLicense": nd_counts,
            "meaning": (
                "These images are licensed no-derivatives: distributing a modified version is "
                "never permitted, and whether a particular downstream use counts as a "
                "modification is not something this tool decides. Redistributing verbatim copies "
                "with attribution is permitted, for CC-BY-NC-ND only noncommercially; see "
                "https://www.fathomnet.org/datause and the license text itself."
            ),
            "toExclude": "re-run with --license listing only the ids you want, e.g. --license CC0,CC-BY",
        }
        # Logged as well as written, because a file in the output directory is not seen by someone
        # who pipes this into a training run and reads only the console.
        logging.warning(
            "%d of %d images in this export are no-derivatives (%s). Distributing a modified "
            "version is never permitted; redistributing verbatim copies with attribution is "
            "permitted, for CC-BY-NC-ND only noncommercially. "
            "See https://www.fathomnet.org/datause. To exclude them, re-run with --license "
            "listing only the ids you want.",
            len(no_deriv),
            len(ims),
            ", ".join(f"{k}: {v}" for k, v in sorted(nd_counts.items())),
        )

    path = os.path.join(output_dir, "licenses.json")
    try:
        with open(path, "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
    except OSError as e:
        logging.error("Error writing {}: {}".format(path, e))
        return True
    logging.info("Wrote license report to {}".format(path))
    return False


def exclude_derived_boxes(image: AImageDTO) -> list:
    """This image's bounding boxes, minus any the server materialized from an outline.

    A derived box is the outline's own extent, stored as a real row so it can carry its own
    license. Exporting it AND the outline it came from emits two detections of one animal, and no
    consumer downstream can tell they are the same thing.

    Only excluded when the outline is also being exported, and only when the server says so. Older
    servers send no ``derivedGeometry``, so this is a no-op there rather than a guess.
    """
    boxes = image.boundingBoxes or []
    if not image.rleMasks:
        return boxes  # nothing to double up with
    return [box for box in boxes if not box.derivedGeometry]


def mask_bbox(mask) -> Optional[tuple]:
    """An outline's extent as (x, y, width, height), or None if the server did not cache it.

    This is what lets a format with no way to hold an outline still place the animal.
    """
    if None in (mask.bboxX, mask.bboxY, mask.bboxWidth, mask.bboxHeight):
        return None
    return (mask.bboxX, mask.bboxY, mask.bboxWidth, mask.bboxHeight)


def write_yolo_line(f, class_index, x, y, width, height, image_width, image_height):
    """One YOLO label line: class, then the box centre and size as fractions of the frame."""
    f.write(
        "{} {} {} {} {}\n".format(
            class_index,
            (x + width / 2) / image_width,
            (y + height / 2) / image_height,
            width / image_width,
            height / image_height,
        )
    )


def write_geometry_report(ims: List[AImageDTO], output_dir: str) -> bool:
    """Write geometry.json: every point and outline, losslessly, whatever the format.

    POINTS live here and only here. COCO's annotation requires a bbox and a point has no extent, so
    the choice is between a sidecar and writing ``bbox: [x, y, 0, 0]`` -- and a zero-area box is
    not a smaller truth, it is a different one that every detection trainer will treat as a real
    object and every area filter will mishandle.

    OUTLINES are here too even though COCO carries them natively, because VOC and YOLO cannot: this
    is the one file that holds the same data regardless of how the dataset was exported.
    ``rleCounts`` is COCO's compressed RLE verbatim, so it can be handed straight to
    ``pycocotools.mask.decode`` with ``size`` as [maskHeight, maskWidth].
    """
    points, masks = [], []
    for image in ims:
        for point in image.points or []:
            points.append({
                "imageUuid": image.uuid, "uuid": point.uuid, "concept": point.concept,
                "x": point.x, "y": point.y, "observer": point.observer,
                "license": point.annotationLicense or UNRECORDED,
            })
        for mask in image.rleMasks or []:
            masks.append({
                "imageUuid": image.uuid, "uuid": mask.uuid, "concept": mask.concept,
                "size": [mask.maskHeight, mask.maskWidth],  # COCO order: height first
                "counts": mask.rleCounts,
                "bbox": mask_bbox(mask), "observer": mask.observer,
                "license": mask.annotationLicense or UNRECORDED,
            })

    if not points and not masks:
        return False  # nothing to say; do not litter the output with an empty file

    report = {
        "note": (
            "Points and segmentation outlines. Points are here rather than in the dataset because "
            "COCO requires a bbox and a point has no extent; a zero-area box would read as a real "
            "object to every trainer. counts is COCO compressed RLE: pass it to "
            "pycocotools.mask.decode with the size given, which is [height, width]."
        ),
        "points": points,
        "masks": masks,
    }
    path = os.path.join(output_dir, "geometry.json")
    try:
        with open(path, "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
    except OSError as e:
        logging.error("Error writing {}: {}".format(path, e))
        return True
    logging.info(
        "Wrote %d point(s) and %d outline(s) to %s", len(points), len(masks), path
    )
    return False


def write_voc(image: AImageDTO, filename: str):
    """Write a single image to a file"""
    with open(filename, "w") as f:
        f.write(image.to_pascal_voc(pretty_print=True))


def download_imgs(args: Arguments, ims: List[AImageDTO]):
    """Download a images to an output dir"""
    flag = 0  # keep track of how many image downloaded
    for image in progressbar.progressbar(ims):
        file_name = os.path.join(
            args.img_dir, f"{image.uuid}.{image.url.split('.')[-1]}"
        )

        # only download if the image does not exist in the outdir
        if not os.path.exists(file_name):
            resp = requests.get(image.url, stream=True)
            resp.raw.decode_content = True
            with open(file_name, "wb") as f:
                copyfileobj(resp.raw, f)
            flag += 1

    logging.info(f"Downloaded {flag} new images to {args.img_dir}")


def retry_without_state_flags(args: Arguments) -> Optional[list]:
    """Diagnose an empty result that should not have been empty.

    Some deployed FathomNet servers return NOTHING as soon as includeVerified or includeUnverified
    is present -- not "no matches", but zero rows for any value, including includeUnverified=True
    on a corpus that is 98% unverified. The same query with the flags omitted returns data.

    fathomnet-generate sends both flags as True by default (they are argparse store_false targets),
    so on such a server EVERY default invocation reports "Found 0 unique images" and exits 0. That
    reads as "your query matched nothing" when it means "this server cannot answer this query",
    and the two send you to completely different places.

    Returns the rows the unfiltered query found, or None if it is genuinely empty.
    """
    base = args.base_constraints
    if base.includeVerified is None and base.includeUnverified is None:
        return None  # the flags were not the problem

    # The SAME question the fetch asked, minus the flags. base_constraints carries no concept --
    # generate_constraints applies those per query -- so probing it directly would ask an
    # unconstrained question and prove nothing about the query that actually came back empty.
    constraints = next(
        iter(generate_constraints(args.concepts, base)), base
    ) if args.concepts else base
    probe = constraints.model_copy(
        update={"includeVerified": None, "includeUnverified": None, "limit": 1, "offset": 0}
    )
    try:
        return images.find(probe) or None
    except Exception:  # noqa: BLE001 - a diagnostic must never become the failure
        return None


def get_images(args: Arguments) -> Optional[List[AImageDTO]]:
    """Get images for the dataset as specified"""
    # Are we counting only?
    counting = args.output is None

    image_uuid_dict = {}
    if args.concepts:  # Concepts specified, generate constraints for each
        # Print concepts specified
        logging.info("Concept(s) specified:")
        for concept in args.concepts:
            logging.info("- {}".format(concept))

        # Get the image data
        logging.info(
            "Fetching image records for {} concept(s)...".format(len(args.concepts))
        )
        for constraints in generate_constraints(args.concepts, args.base_constraints):
            logging.debug(
                "Constraints: {}".format(constraints.model_dump_json(indent=2))
            )
            concept_images = find_images_paged(constraints)
            for image in concept_images:
                image_uuid_dict[image.uuid] = image

        # Remove any unspecified annotations from the images. Boxes, points, and outlines are
        # filtered alike: --concepts is a statement about what the dataset contains, and a mask of
        # a concept the user did not ask for would mint a COCO/YOLO category they did not ask for.
        if not args.include_all:
            for image in image_uuid_dict.values():
                if image.boundingBoxes:
                    image.boundingBoxes = [
                        box
                        for box in image.boundingBoxes
                        if box.concept in args.concepts
                    ]
                if image.points:
                    image.points = [
                        point
                        for point in image.points
                        if point.concept in args.concepts
                    ]
                if image.rleMasks:
                    image.rleMasks = [
                        mask
                        for mask in image.rleMasks
                        if mask.concept in args.concepts
                    ]
    else:  # No concepts specified, use the base constraints
        logging.info("Fetching image records...")
        noconcept_images = find_images_paged(args.base_constraints)
        for image in noconcept_images:
            image_uuid_dict[image.uuid] = image

    # Remove any images that carry no annotations at all. An image annotated only by a point or an
    # outline still holds an animal the writers can export, so only a truly empty image is dropped.
    image_uuid_dict = {
        uuid: image
        for uuid, image in image_uuid_dict.items()
        if image.boundingBoxes or image.points or image.rleMasks
    }

    logging.info(
        "Found {} unique images with annotations".format(len(image_uuid_dict))
    )

    # Compute the number of bounding boxes per concept
    concept_counts = {}
    for image in image_uuid_dict.values():
        for box in image.boundingBoxes or []:
            concept_counts[box.concept] = concept_counts.get(box.concept, 0) + 1

    # Print table of bounding box counts for each concept
    if counting:
        if not concept_counts:
            print("No bounding boxes found")
        else:
            longest_concept = max(concept_counts.keys(), key=len)
            concept_header = "concept"
            concept_len = len(longest_concept) + 1
            concept_len = max(concept_len, len(concept_header) + 1)

            count_header = "# boxes"
            count_len = 9
            count_len = max(count_len, len(count_header) + 1)

            format_str = "{:<" + str(concept_len) + "}|{:>" + str(count_len) + "}"

            print(format_str.format(concept_header, count_header))
            print(format_str.format("-" * concept_len, "-" * 9))
            for concept in sorted(concept_counts.keys()):
                count = concept_counts[concept]
                print(format_str.format(concept, count))

        return None
    else:
        return list(image_uuid_dict.values())


def generate_voc_dataset(ims: List[AImageDTO], output_dir: str) -> bool:
    """Generate a Pascal VOC dataset (folder of annotation XMLs)"""
    error_flag = False

    # Write images to output directory
    for image in ims:
        filename = "{}.{}".format(image.uuid, "xml")
        filename = os.path.join(output_dir, filename)
        logging.debug("Writing VOC {}".format(filename))
        try:
            write_voc(image, filename)
        except OSError as e:
            logging.error("Error writing {}: {}".format(filename, e))
            error_flag = True
    logging.info("Wrote {} VOC files to {}".format(len(ims), output_dir))

    return (
        write_license_report(ims, output_dir)
        or write_geometry_report(ims, output_dir)
        or error_flag
    )


def generate_coco_dataset(ims: List[AImageDTO], output_dir: str) -> bool:
    # Describe the dataset
    coco_info = COCOInfo(
        year=datetime.datetime.now().year,
        version="0",
        description="Generated by FathomNet",
        contributor="FathomNet",
        url="https://fathomnet.org",
        date_created=datetime.datetime.now(),
    )

    # THE LICENSES ACTUALLY PRESENT, one entry per distinct image license in this slice.
    #
    # This used to be a single hardcoded entry -- name "FathomNet", url ".../#/license", which
    # 404s (issue #33) -- stamped on every image of every export. It said nothing true: a CC0
    # slice and a CC-BY-NC-ND slice produced byte-identical license blocks.
    #
    # ids are assigned over the SORTED set so the same slice exports the same ids every run.
    # Otherwise two exports of one query would diff, and a dataset that will not reproduce is hard
    # to cite.
    catalog = license_catalog()
    present = sorted({image.imageLicense or UNRECORDED for image in ims})
    coco_licenses = []
    license_ids = {}
    for idx, spdx in enumerate(present):
        name, url = catalog.get(spdx, (spdx, None))
        license_ids[spdx] = idx
        coco_licenses.append(
            COCOLicense(
                id=idx,
                name=spdx if spdx != UNRECORDED else UNRECORDED,
                # A license with no URL is better than one pointing somewhere wrong. The datause
                # page is the honest destination for "we do not know".
                url=url or "https://www.fathomnet.org/datause",
            )
        )

    # Encode categories in sorted order
    # Categories span boxes AND outlines. An animal annotated only by an outline used to have no
    # category at all, because the set was built from boxes alone.
    concepts = sorted(
        {box.concept for image in ims for box in image.boundingBoxes or []}
        | {mask.concept for image in ims for mask in image.rleMasks or []}
    )
    coco_categories = [
        ObjectDetectionCategory(id=idx, name=concept, supercategory="")
        for idx, concept in enumerate(concepts, start=1)
    ]

    # Encode images and annotations
    coco_images = []
    coco_annotations = []
    rle_segmentations = {}  # annotation id -> COCO RLE, patched in at write time
    for image in ims:
        image_id = len(coco_images) + 1
        coco_image = COCOImage(
            id=image_id,
            width=image.width,
            height=image.height,
            file_name=f"{image.uuid}.{image.url.split('.')[-1]}",
            license=license_ids[image.imageLicense or UNRECORDED],
            flickr_url=image.url,
            coco_url=image.url,
            date_captured=datetime.datetime.fromisoformat(image.timestamp.rstrip("Z"))
            if image.timestamp is not None
            else None,
        )
        coco_images.append(coco_image)

        for box in exclude_derived_boxes(image):
            box_id = len(coco_annotations) + 1
            coco_annotation = ObjectDetectionAnnotation(
                id=box_id,
                image_id=image_id,
                category_id=concepts.index(box.concept) + 1,
                segmentation=[],
                area=float(box.width * box.height),
                bbox=[float(box.x), float(box.y), float(box.width), float(box.height)],
                iscrowd=0,
            )
            coco_annotations.append(coco_annotation)

        # OUTLINES, which this exporter has never emitted. They need no conversion: rleCounts is
        # already COCO's compressed RLE, the same bytes pycocotools reads.
        #
        # It cannot be set here, though. coco_lib types segmentation as List[List[float]] --
        # polygons only -- so passing COCO's {counts, size} form raises a ValidationError. The
        # value is therefore recorded now and patched into the serialised dict below, which keeps
        # ids consistent with the annotations coco_lib built.
        for mask in image.rleMasks or []:
            bbox = mask_bbox(mask)
            if bbox is None or not mask.rleCounts:
                logging.warning(
                    "Skipping outline %s: the server cached no extent for it", mask.uuid
                )
                continue
            mask_id = len(coco_annotations) + 1
            coco_annotations.append(
                ObjectDetectionAnnotation(
                    id=mask_id,
                    image_id=image_id,
                    category_id=concepts.index(mask.concept) + 1,
                    segmentation=[],  # replaced by the RLE below
                    area=float(bbox[2] * bbox[3]),
                    bbox=[float(v) for v in bbox],
                    # iscrowd=1 is what COCO uses for an RLE segmentation, and it is what tells
                    # pycocotools to read counts/size rather than a polygon.
                    iscrowd=1,
                )
            )
            rle_segmentations[mask_id] = {
                "counts": mask.rleCounts,
                "size": [mask.maskHeight, mask.maskWidth],  # COCO order: height first
            }

    # Combine them into a dataset
    coco_dataset = ObjectDetectionDataset(
        info=coco_info,
        licenses=coco_licenses,
        images=coco_images,
        annotations=coco_annotations,
        categories=coco_categories,
    )

    # Write.
    #
    # Serialised through coco_lib, then patched, rather than saved and re-read. The outlines cannot
    # go through its model at all (segmentation is typed to polygons), so the RLE is spliced into
    # the payload it produced -- once, before anything touches the disk.
    output_path = os.path.join(output_dir, "dataset.json")
    payload = json.loads(coco_dataset.to_json())
    for annotation in payload.get("annotations", []):
        segmentation = rle_segmentations.get(annotation.get("id"))
        if segmentation is not None:
            annotation["segmentation"] = segmentation
    try:
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
        logging.info(
            "Wrote COCO dataset to %s (%d annotation(s), %d with an outline)",
            output_path, len(coco_annotations), len(rle_segmentations),
        )
    except OSError as e:
        logging.error("Error writing {}: {}".format(output_path, e))
        return True

    # Per-annotation terms, which COCO has no field for, and the points it cannot hold at all.
    return write_license_report(ims, output_dir) or write_geometry_report(ims, output_dir)


def generate_yolo_dataset(ims: List[AImageDTO], output_dir: str) -> bool:
    """Generate a YOLO dataset (folder of annotation TXTs)"""
    error_flag = False

    # Create the concept -> index mapping
    concepts = sorted(
        {box.concept for image in ims for box in image.boundingBoxes or []}
        | {mask.concept for image in ims for mask in image.rleMasks or []}
    )
    concept_to_index = {concept: idx for idx, concept in enumerate(concepts)}
    masks_as_boxes = [0]  # list so the writer loop below can count into it

    labels_dir = os.path.join(output_dir, "labels")
    if not os.path.exists(labels_dir):
        os.makedirs(labels_dir)

    # Assume images are in a directory called "images"
    images_dir = os.path.join(output_dir, "images")
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)

    # Write annotation YAML file to output directory
    # The licenses present, in the file a YOLO run actually reads. Ultralytics ignores unknown
    # keys, so this costs nothing and means the terms travel with the dataset rather than in a
    # README nobody opens.
    image_licenses = sorted({image.imageLicense or UNRECORDED for image in ims})
    yaml_data = {
        "path": output_dir,
        "train": "images",
        "val": "images",
        "names": {idx: concept for idx, concept in enumerate(concepts)},
        "licenses": {
            "image": image_licenses,
            "note": (
                "The most restrictive license present governs practical use. Per-annotation "
                "licenses are in licenses.json. Terms: https://www.fathomnet.org/datause"
            ),
        },
    }
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    try:
        with open(yaml_path, "w") as f:
            f.write(yaml.dump(yaml_data, indent=2, sort_keys=False))
    except OSError as e:
        logging.error("Error writing {}: {}".format(yaml_path, e))
        return False
    logging.info("Wrote dataset YAML to {}".format(yaml_path))

    # Write annotation files to output directory
    for image in ims:
        filename = "{}.{}".format(image.uuid, "txt")
        filename = os.path.join(labels_dir, filename)
        logging.debug("Writing YOLO {}".format(filename))
        try:
            with open(filename, "w") as f:
                for box in exclude_derived_boxes(image):
                    write_yolo_line(
                        f, concept_to_index[box.concept],
                        box.x, box.y, box.width, box.height,
                        image.width, image.height,
                    )
                # OUTLINES, as detection boxes at their own cached extent.
                #
                # YOLO's segmentation format wants a normalized POLYGON, and what the server has is
                # run-length encoding; converting would mean decoding the mask and tracing contours,
                # which needs numpy in a package that currently depends on none of it, and would
                # approximate the outline rather than carry it.
                #
                # Dropping them instead would be worse: the animal would simply not be in the
                # dataset. So YOLO gets the location, at full precision, and geometry.json keeps
                # the outline itself. The count is logged rather than left to be noticed.
                for mask in image.rleMasks or []:
                    bbox = mask_bbox(mask)
                    if bbox is None:
                        continue
                    write_yolo_line(
                        f, concept_to_index[mask.concept], *bbox,
                        image.width, image.height,
                    )
                    masks_as_boxes[0] += 1
        except OSError as e:
            logging.error("Error writing {}: {}".format(filename, e))
            error_flag = True
    logging.info("Wrote {} YOLO files to {}".format(len(ims), labels_dir))
    if masks_as_boxes[0]:
        logging.warning(
            "%d outline(s) were written as bounding boxes: YOLO's segmentation format needs a "
            "polygon and FathomNet stores run-length encoding. The outlines themselves are in "
            "geometry.json, and --format coco carries them natively.",
            masks_as_boxes[0],
        )

    return (
        write_license_report(ims, output_dir)
        or write_geometry_report(ims, output_dir)
        or error_flag
    )


def generate_dataset(args: Arguments, ims: List[AImageDTO]) -> bool:
    """Call the specified dataset generation function according to the format specified"""
    dataset_func = {
        "voc": generate_voc_dataset,
        "coco": generate_coco_dataset,
        "yolo": generate_yolo_dataset,
    }

    return dataset_func[args.format](ims, args.output)


def get_parser() -> argparse.ArgumentParser:
    """Set up the argument parser"""


def parse_args() -> Arguments:
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description=__doc__)

    valid_imaging_types = [t for t in images.list_imaging_types() if t is not None]
    valid_taxa_providers = taxa.list_taxa_providers()
    valid_contributor_emails = images.find_distinct_submitter()
    valid_owner_institution_codes = darwincore.find_owner_institution_codes()
    valid_dataset_formats = ["voc", "coco", "yolo"]

    parser.add_argument("-v", action="count", default=0, help="Increase verbosity")
    parser.add_argument(
        "--license",
        dest="license",
        type=comma_list,
        help="Comma-separated SPDX ids to keep, e.g. CC0,CC-BY. Filters on the IMAGE license "
        "(whether the pixels may be redistributed). Annotation-level selection is not available "
        "here: POST /boundingboxes/query is the only endpoint that filters on annotation license.",
    )
    parser.add_argument(
        "--skip-unlicensed",
        dest="skip_unlicensed",
        action="store_true",
        help="Leave out images that record no license instead of refusing to export. Off by "
        "default: a dataset that cannot state its terms should not be written by accident.",
    )
    parser.add_argument(
        "-t",
        "--taxa",
        dest="taxa",
        type=str,
        help="Taxonomy provider (to include descendants). Options: {}".format(
            ", ".join(valid_taxa_providers)
        ),
    )
    parser.add_argument(
        "--contributor-email",
        dest="contributor_email",
        type=str,
        help="Contributor email",
    )
    parser.add_argument(
        "--start",
        dest="start_timestamp",
        type=datetime.datetime.fromisoformat,
        help="Start timestamp (formatted as ISO-8601)",
    )
    parser.add_argument(
        "--end",
        dest="end_timestamp",
        type=datetime.datetime.fromisoformat,
        help="End timestamp (formatted as ISO-8601)",
    )
    parser.add_argument(
        "--imaging-types",
        dest="imaging_types",
        type=comma_list,
        help="Comma-separated list of imaging types to include. Options: {}".format(
            ", ".join(valid_imaging_types)
        ),
    )
    parser.add_argument(
        "--exclude-unverified",
        dest="include_unverified",
        action="store_false",
        help="Flag to exclude unverified images",
    )
    parser.add_argument(
        "--exclude-verified",
        dest="include_verified",
        action="store_false",
        help="Flag to exclude verified images",
    )
    parser.add_argument(
        "--min-longitude", dest="min_longitude", type=float, help="Minimum longitude"
    )
    parser.add_argument(
        "--max-longitude", dest="max_longitude", type=float, help="Maximum longitude"
    )
    parser.add_argument(
        "--min-latitude", dest="min_latitude", type=float, help="Minimum latitude"
    )
    parser.add_argument(
        "--max-latitude", dest="max_latitude", type=float, help="Maximum latitude"
    )
    parser.add_argument(
        "--min-depth", dest="min_depth", type=float, help="Minimum depth"
    )
    parser.add_argument(
        "--max-depth", dest="max_depth", type=float, help="Maximum depth"
    )
    parser.add_argument(
        "--institutions",
        dest="owner_institution_codes",
        type=comma_list,
        help="Comma-separated list of owner institution codes to include",
    )
    parser.add_argument(
        "-a",
        "--all",
        dest="all",
        action="store_true",
        help="Flag to include all bounding boxes of other concepts in specified images",
    )
    parser.add_argument(
        "-f",
        "--format",
        dest="format",
        type=lowercase_str,
        default="voc",
        choices=valid_dataset_formats,
        help="Dataset format. Options: {}".format(", ".join(valid_dataset_formats)),
    )
    parser.add_argument(
        "--img-download",
        dest="img_dir",
        default=None,
        type=str,
        help="Local directory to download images",
    )

    list_or_file = parser.add_mutually_exclusive_group(required=False)
    list_or_file.add_argument(
        "-c",
        "--concepts",
        dest="concepts",
        type=comma_list,
        help="Comma-separated list of concepts to include",
    )
    list_or_file.add_argument(
        "--concepts-file",
        dest="concepts_file",
        type=str,
        help="File containing newline-delimited list of concepts to include",
    )

    count_or_output = parser.add_mutually_exclusive_group(required=True)
    count_or_output.add_argument(
        "--count",
        dest="count",
        action="store_true",
        help="Count images and bounding boxes instead of generating a dataset",
    )
    count_or_output.add_argument(
        "-o", "--output", dest="output", type=str, help="Output directory"
    )

    # Parse arguments
    args = parser.parse_args()

    # Set log level
    level = logging.WARNING
    if args.v == 1:
        level = logging.INFO
    elif args.v >= 2:
        level = logging.DEBUG

    logging.basicConfig(level=level)

    # Parse list of concepts
    concepts = []
    if args.concepts:
        concepts = args.concepts
    elif args.concepts_file:
        if os.path.isfile(args.concepts_file):
            with open(args.concepts_file, "r") as f:
                concepts = f.read().splitlines()
            concepts = [line.strip() for line in concepts]  # remove string format

    if not concepts:
        concepts = []

    # Parse taxonomy provider, updating concepts if necessary
    taxa_provider = args.taxa
    if taxa_provider is not None:
        taxa_provider_lower = taxa_provider.lower()
        idx = [p.lower() for p in valid_taxa_providers].index(taxa_provider_lower)
        if idx < 0:
            parser.error("Invalid taxonomy provider: {}".format(taxa_provider))
        else:
            taxa_provider = valid_taxa_providers[idx]

        # Update concepts with all descendants
        new_concepts = []
        for concept in concepts:
            logging.debug("Finding taxa for {}".format(concept))
            if (
                taxa_provider == "fathomnet"
            ):  # SPECIAL CASE: due to a bug in Micronaut, the fast worms provider is used directly for now
                descendants_names = worms.get_descendants_names(concept)
                for new_concept in descendants_names:
                    if new_concept not in new_concepts:
                        new_concepts.append(new_concept)
            else:
                concept_taxa = taxa.find_taxa(
                    taxa_provider, concept
                )  # Includes the concept itself
                for new_taxa in concept_taxa:
                    new_concept = new_taxa.name
                    if new_concept not in new_concepts:
                        new_concepts.append(new_concept)

        logging.debug("Old concepts: {}".format(concepts))
        logging.debug("New concepts: {}".format(new_concepts))
        concepts = new_concepts

    # Parse contributor email
    contributor_email = args.contributor_email
    if contributor_email is not None:
        if contributor_email not in valid_contributor_emails:
            parser.error("Invalid contributor email: {}".format(contributor_email))

    # Parse start timestamp
    start_timestamp = args.start_timestamp
    start_timestamp_str = None
    if start_timestamp is not None:
        if start_timestamp > datetime.datetime.now():
            parser.error("Start timestamp cannot be in the future")
        start_timestamp_str = start_timestamp.isoformat(timespec="milliseconds") + "Z"

    # Parse end timestamp
    end_timestamp = args.end_timestamp
    end_timestamp_str = None
    if end_timestamp is not None:
        if end_timestamp > datetime.datetime.now():
            parser.error("End timestamp cannot be in the future")
        end_timestamp_str = end_timestamp.isoformat(timespec="milliseconds") + "Z"

    # Parse imaging types
    imaging_types = args.imaging_types
    if imaging_types:
        for imaging_type in imaging_types:
            if imaging_type not in valid_imaging_types:
                parser.error("Invalid imaging type: {}".format(imaging_type))

    # Parse unverified/verified flags
    include_unverified = args.include_unverified
    include_verified = args.include_verified

    # Parse longitude/latitude/depth ranges
    min_longitude = args.min_longitude
    max_longitude = args.max_longitude
    min_latitude = args.min_latitude
    max_latitude = args.max_latitude
    min_depth = args.min_depth
    max_depth = args.max_depth

    # Parse list of owner institution codes
    owner_institution_codes = args.owner_institution_codes
    if owner_institution_codes is not None:
        for owner_institution_code in owner_institution_codes:
            if owner_institution_code not in valid_owner_institution_codes:
                parser.error(
                    "Invalid owner institution code: {}".format(owner_institution_code)
                )

    # Pack specified constraints into base constraint instance
    base_constraints = GeoImageConstraints(
        contributorsEmail=contributor_email,
        startTimestamp=start_timestamp_str,
        endTimestamp=end_timestamp_str,
        imagingTypes=imaging_types,
        includeUnverified=include_unverified,
        includeVerified=include_verified,
        minLongitude=min_longitude,
        maxLongitude=max_longitude,
        minLatitude=min_latitude,
        maxLatitude=max_latitude,
        minDepth=min_depth,
        maxDepth=max_depth,
        ownerInstitutionCodes=owner_institution_codes,
    )

    # Create output directory (if it doesn't exist)
    output = args.output  # None if --count flag is set
    if output is not None:
        if not os.path.exists(output):
            logging.info("Creating output directory {}".format(output))
            os.makedirs(output)
        elif not os.path.isdir(output):
            parser.error(
                "Output directory {} exists and is not a directory".format(output)
            )

    # Create image output directory (if it doesn't exist)
    img_dir = args.img_dir  # None if --img_download flag is not called
    if img_dir is not None:
        if not os.path.exists(img_dir):
            logging.info("Creating output directory {}".format(img_dir))
            os.makedirs(img_dir)
        elif not os.path.isdir(img_dir):
            parser.error(
                "Image download output directory {} exists and is not a directory".format(
                    img_dir
                )
            )

    logging.info("Successfully parsed flags")

    # Pack everything into an arguments instance
    return Arguments(
        output=output,
        concepts=concepts,
        base_constraints=base_constraints,
        include_all=args.all,
        format=args.format,
        img_dir=args.img_dir,
        license=args.license,
        skip_unlicensed=args.skip_unlicensed,
    )


def main():
    """Entry point for the script."""
    args = parse_args()  # Will exit the script on error
    try:
        dataset_images = get_images(args)  # Get the images
    except KeyboardInterrupt:
        logging.info("Image querying interrupted by user")
        exit(0)

    if dataset_images is None:
        # Count mode. get_images has printed its table and there is nothing to write; None is its
        # success value, not an empty result, and conflating the two here made every successful
        # count run the empty-result diagnosis below and exit 1 against a healthy server.
        exit(0)

    if not dataset_images:  # Ensure there are images to use
        # An empty result is normally just an empty result. But if the review-state flags were sent
        # and the same query without them finds data, the server has the defect described in
        # retry_without_state_flags and the silence is misleading rather than informative.
        if retry_without_state_flags(args) is not None:
            logging.error(
                "No images matched, but the same query WITHOUT --exclude-unverified / "
                "--exclude-verified does return data. This server returns nothing whenever a "
                "review-state flag is present, which is a server defect rather than an empty "
                "result: fathomnet-generate sends both flags by default, so every query hits it. "
                "There is no client-side workaround that preserves the filter; the server needs "
                "the fix. Until then the data is reachable through "
                "fathomnet.api.images.find_by_concept()."
            )
            exit(1)
        exit(0)

    # Licensing, before anything is written. Filter first so the gate only judges rows that were
    # going to be exported: narrowing to --license CC0 should not fail because some image outside
    # the requested terms happens to be unlicensed.
    if args.license:
        dataset_images = filter_by_license(dataset_images, args.license)
        if not dataset_images:
            logging.error(
                "No images match the requested license(s): %s", ", ".join(args.license)
            )
            exit(1)
    dataset_images = enforce_licenses(dataset_images, args.skip_unlicensed)
    if not dataset_images:
        logging.error("Every image was skipped for want of a license; nothing to write.")
        exit(1)

    try:
        error = generate_dataset(args, dataset_images)  # Generate the dataset
    except KeyboardInterrupt:
        logging.info("Dataset generation interrupted by user")
        exit(0)

    if args.img_dir:
        try:
            download_imgs(
                args, dataset_images
            )  # download the images to specified output directory
        except KeyboardInterrupt:
            logging.info("Image download interrupted by user")
            exit(0)
    else:
        exit(0)

    if error:
        logging.error("Error generating dataset.")
        exit(1)
