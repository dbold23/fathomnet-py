import json
import os
import tempfile
from unittest import TestCase, mock

from fathomnet.dto import (
    ABoundingBoxDTO,
    AImageDTO,
    APointDTO,
    ARleMaskDTO,
    GeoImageConstraints,
)
from fathomnet.scripts.fathomnet_generate import (
    UNRECORDED,
    enforce_licenses,
    exclude_derived_boxes,
    filter_by_license,
    Arguments,
    get_images,
    main,
    retry_without_state_flags,
    write_geometry_report,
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

    def test_report_matches_the_exported_annotation_set(self):
        """"Per-annotation" means the annotations the export CONTAINS: every point and outline
        term, and not the derived boxes the writers exclude from the dataset."""
        image = AImageDTO(
            uuid="a", imageLicense="CC0",
            boundingBoxes=[
                ABoundingBoxDTO(uuid="drawn", concept="Sebastes", x=0, y=0, width=1, height=1,
                                annotationLicense="CC0"),
                ABoundingBoxDTO(uuid="derived", concept="Sebastes", x=0, y=0, width=1, height=1,
                                annotationLicense="CC-BY", derivedGeometry=True),
            ],
            points=[APointDTO(uuid="p", concept="Sebastes", x=1, y=2, annotationLicense="CC0")],
            rleMasks=[ARleMaskDTO(uuid="m", concept="Sebastes", maskWidth=4, maskHeight=4,
                                  rleCounts="16", annotationLicense="CC-BY")],
        )
        with tempfile.TemporaryDirectory() as d:
            write_license_report([image], d)
            report = json.load(open(os.path.join(d, "licenses.json")))

        # The derived box's CC-BY is not counted: its outline is exported instead, and the
        # writers exclude the box. The mask's and point's terms are, because they are exported.
        self.assertEqual(report["annotationLicenseCounts"], {"CC0": 2, "CC-BY": 1})
        entries = report["images"]["a"]["annotations"]
        self.assertEqual({e["uuid"] for e in entries}, {"drawn", "p", "m"})
        self.assertEqual({e["type"] for e in entries}, {"boundingBox", "point", "rleMask"})

    def test_a_derived_box_is_counted_when_its_outline_is_not_exported(self):
        """Same rule as the writers, both halves: without the outline the derived box IS the
        dataset's record of that animal, so its terms belong in the report."""
        image = AImageDTO(
            uuid="a", imageLicense="CC0",
            boundingBoxes=[ABoundingBoxDTO(uuid="derived", concept="Sebastes", x=0, y=0,
                                           width=1, height=1, annotationLicense="CC-BY",
                                           derivedGeometry=True)],
        )
        with tempfile.TemporaryDirectory() as d:
            write_license_report([image], d)
            report = json.load(open(os.path.join(d, "licenses.json")))
        self.assertEqual(report["annotationLicenseCounts"], {"CC-BY": 1})

    def test_a_no_derivatives_image_is_named_in_the_report(self):
        """51% of the corpus is CC-BY-NC-ND, so silence here is the common case, not a rare one."""
        ims = [_image("a", "CC-BY-NC-ND", ["CC-BY-NC"]), _image("b", "CC0", ["CC0"])]
        with tempfile.TemporaryDirectory() as d:
            write_license_report(ims, d)
            report = json.load(open(os.path.join(d, "licenses.json")))

        nd = report["noDerivatives"]
        self.assertEqual(nd["imageCount"], 1)
        self.assertEqual(nd["ofTotal"], 2)
        self.assertEqual(nd["byLicense"], {"CC-BY-NC-ND": 1})

    def test_both_no_derivatives_licenses_are_recognised(self):
        """CC-BY-ND is the one an NC-focused reader forgets; it restricts derivatives just as hard."""
        ims = [_image("a", "CC-BY-ND", ["CC-BY"]), _image("b", "CC-BY-NC-ND", ["CC-BY-NC"])]
        with tempfile.TemporaryDirectory() as d:
            write_license_report(ims, d)
            report = json.load(open(os.path.join(d, "licenses.json")))
        self.assertEqual(report["noDerivatives"]["byLicense"], {"CC-BY-ND": 1, "CC-BY-NC-ND": 1})

    def test_the_nd_meaning_does_not_overclaim_for_nc_nd(self):
        """CC-BY-NC-ND permits verbatim redistribution only noncommercially. An unqualified
        "redistributing them unmodified, with attribution, is permitted" grants a permission the
        majority licence of the corpus does not, in the one sentence people will quote."""
        ims = [_image("a", "CC-BY-NC-ND", ["CC-BY-NC"])]
        with tempfile.TemporaryDirectory() as d:
            with self.assertLogs(level="WARNING") as logs:
                write_license_report(ims, d)
            report = json.load(open(os.path.join(d, "licenses.json")))

        meaning = report["noDerivatives"]["meaning"]
        self.assertNotIn("unmodified, with attribution, is permitted", meaning)
        self.assertIn("never permitted", meaning)
        self.assertIn("noncommercially", meaning)

        warning = "\n".join(logs.output)
        self.assertNotIn("unmodified with attribution is permitted", warning)
        self.assertIn("noncommercially", warning)

    def test_no_nd_section_when_nothing_is_restricted(self):
        """A warning that fires on a clean export teaches people to ignore warnings."""
        ims = [_image("a", "CC0", ["CC0"]), _image("b", "CC-BY-NC", ["CC-BY-NC"])]
        with tempfile.TemporaryDirectory() as d:
            write_license_report(ims, d)
            report = json.load(open(os.path.join(d, "licenses.json")))
        self.assertNotIn("noDerivatives", report)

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


class TestGeometryExport(TestCase):
    """Points and outlines, which no format carried until now.

    ``AImageDTO`` declared neither, so both were dropped at parse time and COCO's ``segmentation``
    was hardcoded ``[]``. An animal annotated only by an outline did not appear in an export at all.
    """

    def _mask(self, uuid="m", concept="Sebastes", license=None):
        return ARleMaskDTO(
            uuid=uuid, concept=concept, maskWidth=100, maskHeight=80,
            rleCounts="52203", bboxX=10, bboxY=20, bboxWidth=5, bboxHeight=6,
            annotationLicense=license,
        )

    def test_masks_and_points_survive_parsing(self):
        image = AImageDTO.from_dict({
            "uuid": "u",
            "points": [{"concept": "Sebastes", "x": 1, "y": 2, "annotationLicense": "CC0"}],
            "rleMasks": [{"concept": "Sebastes", "rleCounts": "52203", "maskWidth": 4,
                          "maskHeight": 4, "annotationLicense": "CC-BY-NC"}],
        })
        self.assertEqual(image.points[0].x, 1)
        self.assertEqual(image.rleMasks[0].rleCounts, "52203")
        self.assertEqual(image.rleMasks[0].annotationLicense, "CC-BY-NC")

    def test_a_derived_box_is_dropped_when_its_outline_is_exported(self):
        """One animal, one detection. A materialized box and its outline are the same thing."""
        image = AImageDTO(
            uuid="u",
            boundingBoxes=[
                ABoundingBoxDTO(uuid="drawn", concept="Sebastes", x=0, y=0, width=1, height=1),
                ABoundingBoxDTO(uuid="derived", concept="Sebastes", x=0, y=0, width=1, height=1,
                                derivedGeometry=True),
            ],
            rleMasks=[self._mask()],
        )
        self.assertEqual([b.uuid for b in exclude_derived_boxes(image)], ["drawn"])

    def test_a_derived_box_is_KEPT_when_no_outline_is_exported(self):
        """Without the outline it is the only record of that animal, so dropping it loses data."""
        image = AImageDTO(
            uuid="u",
            boundingBoxes=[ABoundingBoxDTO(uuid="derived", concept="Sebastes", x=0, y=0,
                                           width=1, height=1, derivedGeometry=True)],
        )
        self.assertEqual([b.uuid for b in exclude_derived_boxes(image)], ["derived"])

    def test_an_older_server_sends_no_flag_and_nothing_is_dropped(self):
        image = AImageDTO(
            uuid="u",
            boundingBoxes=[ABoundingBoxDTO(uuid="b", concept="Sebastes", x=0, y=0,
                                           width=1, height=1)],
            rleMasks=[self._mask()],
        )
        self.assertEqual(len(exclude_derived_boxes(image)), 1)

    def test_voc_carries_the_outline_and_flags_segmented(self):
        image = AImageDTO(uuid="u", url="http://x/a.jpg", width=100, height=80,
                          rleMasks=[self._mask(license="CC-BY-NC")])
        xml = image.to_pascal_voc()
        self.assertIn("<segmented>1</segmented>", xml)
        self.assertIn("coco-compressed-rle", xml)
        self.assertIn("<counts>52203</counts>", xml)
        self.assertIn("<license>CC-BY-NC</license>", xml)

    def test_geometry_report_records_points_and_masks(self):
        image = AImageDTO(
            uuid="u",
            points=[APointDTO(uuid="p", concept="Sebastes", x=7, y=8, annotationLicense="CC0")],
            rleMasks=[self._mask(license="CC-BY")],
        )
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(write_geometry_report([image], d))
            report = json.load(open(os.path.join(d, "geometry.json")))
        self.assertEqual(report["points"][0]["x"], 7)
        self.assertEqual(report["points"][0]["license"], "CC0")
        # COCO's size is [height, width]; getting this backwards silently transposes every mask.
        self.assertEqual(report["masks"][0]["size"], [80, 100])
        self.assertEqual(report["masks"][0]["bbox"], [10, 20, 5, 6])

    def test_no_geometry_writes_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(write_geometry_report([_image("a", "CC0")], d))
            self.assertFalse(os.path.exists(os.path.join(d, "geometry.json")))


class TestEmptyResultDiagnosis(TestCase):
    """An empty result and a broken server look identical from the command line.

    fathomnet-generate sends includeVerified and includeUnverified as True by default -- they are
    argparse store_false targets -- and some deployed servers return zero rows whenever either flag
    is present, for any value. The tool reported "Found 0 unique images" and exited 0, which reads
    as "your query matched nothing" when it means "this server cannot answer this query".
    """

    def _args(self, **kw):
        base = GeoImageConstraints(includeVerified=True, includeUnverified=True, **kw)
        return Arguments(
            output="/tmp/x", concepts=["Sebastes"], base_constraints=base,
            include_all=False, format="coco", img_dir=None,
        )

    def test_reports_a_defect_when_dropping_the_flags_finds_data(self):
        with mock.patch("fathomnet.api.images.find", return_value=[AImageDTO(uuid="a")]):
            self.assertIsNotNone(retry_without_state_flags(self._args()))

    def test_stays_silent_when_the_query_is_genuinely_empty(self):
        """Without this the tool would cry defect on every legitimately empty search."""
        with mock.patch("fathomnet.api.images.find", return_value=[]):
            self.assertIsNone(retry_without_state_flags(self._args()))

    def test_does_not_probe_when_no_state_flag_was_sent(self):
        """If the flags were not sent they cannot be the cause, and the probe is wasted traffic."""
        args = self._args()
        args.base_constraints = GeoImageConstraints()
        with mock.patch("fathomnet.api.images.find") as find:
            self.assertIsNone(retry_without_state_flags(args))
            find.assert_not_called()

    def test_a_failing_probe_never_becomes_the_failure(self):
        with mock.patch("fathomnet.api.images.find", side_effect=ValueError("boom")):
            self.assertIsNone(retry_without_state_flags(self._args()))


class TestAnnotationKeepPredicate(TestCase):
    """get_images used to keep only images with bounding boxes.

    An image whose only annotation is an outline or a point was dropped before any writer ran, so
    the animal appeared in no export in any format -- the writers handle both, the pre-filter
    never let them see one. The --concepts strip had the same blind spot from the other side:
    it removed non-matching boxes but let masks and points of unrequested concepts through.
    """

    def _args(self, concepts):
        return Arguments(
            output="/tmp/x", concepts=concepts, base_constraints=GeoImageConstraints(),
            include_all=False, format="coco", img_dir=None,
        )

    def _point(self, uuid="p", concept="Sebastes"):
        return APointDTO(uuid=uuid, concept=concept, x=1, y=2)

    def _mask(self, uuid="m", concept="Sebastes"):
        return ARleMaskDTO(uuid=uuid, concept=concept, maskWidth=4, maskHeight=4,
                           rleCounts="16")

    def test_an_outline_only_image_survives_to_the_writers(self):
        image = AImageDTO(uuid="u", rleMasks=[self._mask()])
        with mock.patch("fathomnet.api.images.find", return_value=[image]):
            kept = get_images(self._args(["Sebastes"]))
        self.assertEqual([i.uuid for i in kept], ["u"])

    def test_a_point_only_image_survives_to_the_writers(self):
        image = AImageDTO(uuid="u", points=[self._point()])
        with mock.patch("fathomnet.api.images.find", return_value=[image]):
            kept = get_images(self._args(["Sebastes"]))
        self.assertEqual([i.uuid for i in kept], ["u"])

    def test_an_image_with_no_annotations_at_all_is_still_dropped(self):
        """Widening the predicate must not admit images with nothing to export."""
        with mock.patch("fathomnet.api.images.find", return_value=[AImageDTO(uuid="u")]):
            self.assertEqual(get_images(self._args(["Sebastes"])), [])

    def test_concepts_filters_points_and_masks_like_boxes(self):
        """A mask of an unrequested concept would otherwise mint a COCO/YOLO category the user
        explicitly did not ask for."""
        image = AImageDTO(
            uuid="u",
            boundingBoxes=[
                ABoundingBoxDTO(uuid="b1", concept="Sebastes", x=0, y=0, width=1, height=1),
                ABoundingBoxDTO(uuid="b2", concept="Grimpoteuthis", x=0, y=0, width=1, height=1),
            ],
            points=[self._point("p1"), self._point("p2", "Grimpoteuthis")],
            rleMasks=[self._mask("m1"), self._mask("m2", "Grimpoteuthis")],
        )
        with mock.patch("fathomnet.api.images.find", return_value=[image]):
            (kept,) = get_images(self._args(["Sebastes"]))
        self.assertEqual([b.concept for b in kept.boundingBoxes], ["Sebastes"])
        self.assertEqual([p.concept for p in kept.points], ["Sebastes"])
        self.assertEqual([m.concept for m in kept.rleMasks], ["Sebastes"])

    def test_an_image_the_strip_emptied_is_dropped(self):
        """The strip runs before the keep-predicate, so an image whose every annotation names an
        unrequested concept leaves with zero annotations and must not stay."""
        image = AImageDTO(uuid="u", rleMasks=[self._mask("m", "Grimpoteuthis")])
        with mock.patch("fathomnet.api.images.find", return_value=[image]):
            self.assertEqual(get_images(self._args(["Sebastes"])), [])


class TestCountMode(TestCase):
    """--count prints its table and writes nothing; get_images signals it by returning None.

    main() used to test that with ``if not dataset_images``, conflating count-mode success with an
    empty result. The review-state flags are sent by default, so every successful count then ran
    the empty-result diagnosis, found data (there IS data), reported a server defect, and exited 1.
    """

    def test_a_successful_count_exits_0_and_never_probes(self):
        args = Arguments(
            output=None, concepts=["Sebastes"],
            base_constraints=GeoImageConstraints(includeVerified=True, includeUnverified=True),
            include_all=False, format="coco", img_dir=None,
        )
        with mock.patch("fathomnet.scripts.fathomnet_generate.parse_args", return_value=args):
            with mock.patch(
                "fathomnet.api.images.find", return_value=[_image("a", "CC0", ["CC0"])]
            ) as find:
                with self.assertRaises(SystemExit) as cm:
                    main()
        self.assertEqual(cm.exception.code, 0, "a count that succeeded is not a failure")
        self.assertEqual(find.call_count, 1, "the empty-result probe must not run after a count")
