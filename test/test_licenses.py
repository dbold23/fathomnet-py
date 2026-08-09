import json
import os
import tempfile
from unittest import TestCase, mock

from fathomnet.dto import ABoundingBoxDTO, AImageDTO
from fathomnet.scripts.fathomnet_generate import (
    UNRECORDED,
    enforce_licenses,
    filter_by_license,
    write_license_report,
)


def _image(uuid, image_license=None, box_licenses=()):
    return AImageDTO(
        uuid=uuid,
        url="http://example.org/{}.jpg".format(uuid),
        width=4,
        height=4,
        imageLicense=image_license,
        boundingBoxes=[
            ABoundingBoxDTO(
                uuid="{}-box-{}".format(uuid, i),
                concept="Sebastes",
                x=0,
                y=0,
                width=1,
                height=1,
                annotationLicense=lic,
            )
            for i, lic in enumerate(box_licenses)
        ],
    )


class TestDTOLicenseFields(TestCase):
    def test_licenses_survive_parsing(self):
        """The server has been sending these all along; pydantic's extra="ignore" dropped them."""
        image = AImageDTO.from_dict(
            {
                "uuid": "u",
                "imageLicense": "CC0",
                "annotationLicense": "CC-BY",
                "boundingBoxes": [{"concept": "Sebastes", "annotationLicense": "CC-BY-NC"}],
            }
        )
        self.assertEqual(image.imageLicense, "CC0")
        self.assertEqual(image.annotationLicense, "CC-BY")
        self.assertEqual(image.boundingBoxes[0].annotationLicense, "CC-BY-NC")

    def test_absent_licenses_are_none_not_an_error(self):
        """Production serves none of these. Parsing must keep working against it, unchanged."""
        image = AImageDTO.from_dict({"uuid": "u", "boundingBoxes": [{"concept": "Sebastes"}]})
        self.assertIsNone(image.imageLicense)
        self.assertIsNone(image.boundingBoxes[0].annotationLicense)

    def test_voc_omits_the_element_when_nothing_is_recorded(self):
        """An empty <license/> reads as a license of "", which is a claim. Absence is not."""
        self.assertNotIn("<license>", _image("u").to_pascal_voc())
        self.assertIn("<license>CC0</license>", _image("u", "CC0").to_pascal_voc())


class TestLicenseFilter(TestCase):
    def test_filter_narrows_to_the_requested_ids(self):
        ims = [_image("a", "CC0"), _image("b", "CC-BY"), _image("c", "CC-BY-NC")]
        self.assertEqual([i.uuid for i in filter_by_license(ims, ["CC0", "CC-BY"])], ["a", "b"])

    def test_filter_ignores_surrounding_whitespace(self):
        ims = [_image("a", "CC0"), _image("b", "CC-BY")]
        self.assertEqual(len(filter_by_license(ims, [" CC0 ", ""])), 1)

    def test_unlicensed_images_never_match_a_filter(self):
        self.assertEqual(filter_by_license([_image("a")], ["CC0"]), [])


class TestLicenseGate(TestCase):
    """The gate has to tell "this row is unlicensed" from "this server cannot say".

    Both arrive as ``imageLicense is None`` and they call for opposite responses: refuse in the
    first case, warn and continue in the second. Getting it backwards either ships a dataset whose
    terms were invented, or breaks every export for every user of a server that predates the
    feature -- which is every production user today.
    """

    def test_refuses_when_the_server_can_state_licenses_and_a_row_does_not(self):
        ims = [_image("a", "CC0"), _image("b")]
        with mock.patch("fathomnet.api.licenses.supported", return_value=True):
            with self.assertRaises(SystemExit) as cm:
                enforce_licenses(ims, skip_unlicensed=False)
        self.assertEqual(cm.exception.code, 1, "a refusal must be a non-zero exit, not a warning")

    def test_skip_unlicensed_drops_those_rows_and_continues(self):
        ims = [_image("a", "CC0"), _image("b")]
        with mock.patch("fathomnet.api.licenses.supported", return_value=True):
            kept = enforce_licenses(ims, skip_unlicensed=True)
        self.assertEqual([i.uuid for i in kept], ["a"])

    def test_does_NOT_refuse_when_the_server_predates_licenses(self):
        """The regression that matters most: this is every user of today's production."""
        ims = [_image("a"), _image("b")]
        with mock.patch("fathomnet.api.licenses.supported", return_value=False):
            kept = enforce_licenses(ims, skip_unlicensed=False)
        self.assertEqual(len(kept), 2, "refusing here fixes nothing and breaks everyone")

    def test_a_fully_licensed_slice_passes_untouched(self):
        ims = [_image("a", "CC0"), _image("b", "CC-BY")]
        with mock.patch("fathomnet.api.licenses.supported", return_value=True):
            self.assertEqual(len(enforce_licenses(ims, skip_unlicensed=False)), 2)


class TestLicenseReport(TestCase):
    def test_report_accounts_for_every_annotation(self):
        ims = [
            _image("a", "CC0", ["CC0", "CC-BY-NC"]),
            _image("b", "CC-BY", ["CC-BY"]),
        ]
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(write_license_report(ims, d))
            report = json.load(open(os.path.join(d, "licenses.json")))

        self.assertEqual(report["annotationLicenseCounts"], {"CC0": 1, "CC-BY-NC": 1, "CC-BY": 1})
        counted = sum(len(v["annotations"]) for v in report["images"].values())
        self.assertEqual(counted, 3)

    def test_one_image_can_hold_annotations_under_different_licenses(self):
        """The case COCO cannot express, and the reason this sidecar exists."""
        with tempfile.TemporaryDirectory() as d:
            write_license_report([_image("a", "CC0", ["CC0", "CC-BY-NC"])], d)
            report = json.load(open(os.path.join(d, "licenses.json")))
        licenses = {a["license"] for a in report["images"]["a"]["annotations"]}
        self.assertEqual(licenses, {"CC0", "CC-BY-NC"})

    def test_unrecorded_is_named_not_left_blank(self):
        with tempfile.TemporaryDirectory() as d:
            write_license_report([_image("a", None, [None])], d)
            report = json.load(open(os.path.join(d, "licenses.json")))
        self.assertEqual(report["images"]["a"]["imageLicense"], UNRECORDED)
        self.assertEqual(report["annotationLicenseCounts"], {UNRECORDED: 1})
