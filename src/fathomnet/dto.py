# dto.py (fathomnet-py)
import os
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from lxml import etree
from lxml.builder import E
from requests.auth import AuthBase


class DTO(BaseModel):
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DTO":
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class AImageDTO(DTO):
    id: Optional[int] = None
    uuid: Optional[str] = None
    url: Optional[str] = None
    valid: Optional[bool] = None
    imagingType: Optional[str] = None
    depthMeters: Optional[float] = None
    height: Optional[int] = None
    lastValidation: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude: Optional[float] = None
    salinity: Optional[float] = None
    temperatureCelsius: Optional[float] = None
    oxygenMlL: Optional[float] = None
    pressureDbar: Optional[float] = None
    mediaType: Optional[str] = None
    modified: Optional[str] = None
    sha256: Optional[str] = None
    contributorsEmail: Optional[str] = None
    tags: Optional[List["ATagDTO"]] = None
    timestamp: Optional[str] = None
    width: Optional[int] = None
    boundingBoxes: Optional[List["ABoundingBoxDTO"]] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None

    # Two INDEPENDENT licence axes, and neither can be computed from the other.
    #
    #   imageLicense      may a derivative be made from these pixels? Includes CC-BY-NC-ND, which
    #                     is 51% of the corpus and permits no derivative at all.
    #   annotationLicense the terms a NEW annotation on this image inherits when the contributor
    #                     states none. A different question with a different answer: on the
    #                     FathomNet corpus 643,973 images have the two axes disagreeing.
    #
    # Both are Optional and both were previously dropped in silence: pydantic v2 defaults to
    # extra="ignore", so the server has been sending these and this client has been discarding
    # them at parse time. Declaring them is the whole fix on the read side.
    imageLicense: Optional[str] = None
    annotationLicense: Optional[str] = None

    # The other two geometry types. Absent from this DTO until now, so points and outlines were
    # dropped at parse time and could not be exported in any format.
    points: Optional[List["APointDTO"]] = None
    rleMasks: Optional[List["ARleMaskDTO"]] = None

    def to_pascal_voc(
        self, path: Optional[str] = None, pretty_print: bool = False
    ) -> str:
        """Convert to a Pascal VOC.

        :param path: Path to the image file, defaults to using the image URL if available
        :type path: Optional[str], optional
        :param pretty_print: Set true to add indentation and newlines in XML, defaults to False
        :type pretty_print: bool, optional
        :raises ValueError: Raised if both the path and image URL are unspecified
        :return: Pascal VOC encoded string
        :rtype: str
        """
        if path is None:  # If no path provided, use URL
            if self.url is None:
                raise ValueError(
                    "Either the path argument or the image URL must be specified."
                )
            path = self.url

        # Parse the folder name and file name
        dir_path, base_name = os.path.split(path)
        folder_name = os.path.basename(dir_path)

        # Encode bounding box data into object tags.
        #
        # A box the server MATERIALIZED from an outline is left out when that outline is also being
        # written: they describe one animal, and emitting both makes two.
        boxes = self.boundingBoxes or []
        if self.rleMasks:
            boxes = [box for box in boxes if not box.derivedGeometry]
        objects = [
            E.object(
                E.name(
                    box.concept
                    + (
                        " {}".format(box.altConcept)
                        if box.altConcept is not None
                        else ""
                    )
                ),
                E.pose("Unspecified"),
                E.truncated(
                    str(int(box.truncated) if box.truncated is not None else 0)
                ),
                E.difficult("0"),
                E.occluded(str(int(box.occluded) if box.occluded is not None else 0)),
                # This contribution's own terms. NOT a standard Pascal VOC element -- VOC has no
                # concept of licensing at all -- but every VOC consumer reads by tag name and
                # ignores what it does not know, and the alternative is writing a file that cannot
                # state the terms of the thing it describes. Omitted entirely when unrecorded,
                # rather than written as an empty tag that reads like a licence of "".
                *(
                    [E.license(box.annotationLicense)]
                    if box.annotationLicense is not None
                    else []
                ),
                E.bndbox(
                    E.xmin(str(1 + box.x)),
                    E.xmax(str(1 + box.x + box.width)),
                    E.ymin(str(1 + box.y)),
                    E.ymax(str(1 + box.y + box.height)),
                ),
            )
            for box in boxes
        ]

        # OUTLINES. Pascal VOC has no way to hold a segmentation inline -- it expects a separate
        # mask PNG per image and a <segmented> flag -- so each one is written as an object at its
        # cached extent, carrying the run-length encoding in an <rle> element beside the box.
        # That way a VOC consumer sees the animal in the place it is, and anything that wants the
        # actual outline can still find it without a second file.
        #
        # Points are deliberately NOT here. A VOC <object> is expected to carry a <bndbox>, and a
        # point has no extent; writing one with a zero-size box would put an object with no size in
        # front of every trainer that reads this. They go to geometry.json instead.
        for mask in self.rleMasks or []:
            if None in (mask.bboxX, mask.bboxY, mask.bboxWidth, mask.bboxHeight):
                continue
            objects.append(
                E.object(
                    E.name(
                        mask.concept
                        + (
                            " {}".format(mask.altConcept)
                            if mask.altConcept is not None
                            else ""
                        )
                    ),
                    E.pose("Unspecified"),
                    E.truncated(
                        str(int(mask.truncated) if mask.truncated is not None else 0)
                    ),
                    E.difficult("0"),
                    E.occluded(
                        str(int(mask.occluded) if mask.occluded is not None else 0)
                    ),
                    *(
                        [E.license(mask.annotationLicense)]
                        if mask.annotationLicense is not None
                        else []
                    ),
                    E.bndbox(
                        E.xmin(str(1 + mask.bboxX)),
                        E.xmax(str(1 + mask.bboxX + mask.bboxWidth)),
                        E.ymin(str(1 + mask.bboxY)),
                        E.ymax(str(1 + mask.bboxY + mask.bboxHeight)),
                    ),
                    # COCO compressed RLE verbatim. height/width rather than a COCO-ordered pair,
                    # because an XML element can afford to name its own axes.
                    E.rle(
                        E.encoding("coco-compressed-rle"),
                        E.height(str(mask.maskHeight)),
                        E.width(str(mask.maskWidth)),
                        E.counts(mask.rleCounts or ""),
                    ),
                )
            )

        # Encode annotation data
        annotation = E.annotation(
            E.folder(folder_name),
            E.filename(base_name),
            E.path(path),
            E.source(
                E.database("FathomNet"),
                # The IMAGE axis, which is the one that governs whether the pixels may be
                # redistributed at all. Kept next to <database> because both describe provenance
                # of the file rather than of any single annotation in it.
                *(
                    [E.license(self.imageLicense)]
                    if self.imageLicense is not None
                    else []
                ),
            ),
            E.size(E.width(str(self.width)), E.height(str(self.height)), E.depth("3")),
            E.segmented("1" if self.rleMasks else "0"),
            *objects,
        )

        return etree.tostring(annotation, pretty_print=pretty_print).decode()


class ATagDTO(DTO):
    id: Optional[int] = None
    uuid: Optional[str] = None
    key: Optional[str] = None
    mediaType: Optional[str] = None
    value: Optional[str] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None
    image: Optional[AImageDTO] = None


class TagDTO(ATagDTO):
    imageUuid: Optional[str] = None


class ReviewState(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"


class ABoundingBoxDTO(DTO):
    id: Optional[int] = None
    uuid: Optional[str] = None
    userDefinedKey: Optional[str] = None
    concept: Optional[str] = None
    altConcept: Optional[str] = None
    image: Optional[AImageDTO] = None
    groupOf: Optional[bool] = None
    height: Optional[int] = None
    occluded: Optional[bool] = None
    observer: Optional[str] = None
    truncated: Optional[bool] = None
    width: Optional[int] = None
    x: Optional[int] = None
    y: Optional[int] = None
    rejected: Optional[bool] = None
    reviewState: Optional[ReviewState] = None
    reviewer: Optional[str] = None
    lastReviewedTimestamp: Optional[str] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None

    # The terms THIS contribution came under, which is not the image's terms and not the
    # observation's. One animal can carry a box from one contributor and an outline from another
    # under different licences, so this belongs on the geometry and cannot be lifted to the image.
    annotationLicense: Optional[str] = None

    # Provenance. derivedGeometry marks a box the server MATERIALIZED from an outline rather than
    # one a person drew: same animal, same rectangle, generated. An exporter that emits both it and
    # the outline it came from produces two detections of one animal, which is a labelling error
    # that no downstream consumer can detect. See exclude_derived_boxes.
    derivedFromUuid: Optional[str] = None
    derivedGeometry: Optional[bool] = None


class LicenseDTO(DTO):
    """An entry in the server's licence catalog.

    ``selectable`` is the field that matters and the one that is easy to ignore: the catalog lists
    every licence the corpus CONTAINS, including legacy ids like CC-BY-NC-ND that a new
    contribution may no longer be created under. Offering the full list as choices would let a
    caller select terms the server will refuse.
    """

    spdxId: Optional[str] = None
    name: Optional[str] = None
    url: Optional[str] = None
    selectable: Optional[bool] = None


class APointDTO(DTO):
    """A point annotation: an animal's location, with no extent.

    Not a degenerate bounding box. A point asserts "the thing is here" and says nothing about how
    big it is, so writing it as a zero-area box would hand every detection trainer an object with
    no size.
    """

    id: Optional[int] = None
    uuid: Optional[str] = None
    userDefinedKey: Optional[str] = None
    concept: Optional[str] = None
    altConcept: Optional[str] = None
    groupOf: Optional[bool] = None
    occluded: Optional[bool] = None
    observer: Optional[str] = None
    truncated: Optional[bool] = None
    x: Optional[int] = None
    y: Optional[int] = None
    reviewState: Optional[ReviewState] = None
    reviewer: Optional[str] = None
    lastReviewedTimestamp: Optional[str] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None
    annotationLicense: Optional[str] = None


class ARleMaskDTO(DTO):
    """A segmentation outline, stored as COCO run-length encoding.

    ``rleCounts`` is COCO's own COMPRESSED RLE string -- the same bytes pycocotools reads -- so it
    needs no conversion to appear in a COCO ``segmentation`` field. ``maskWidth``/``maskHeight`` are
    the frame it was traced against and are what COCO's ``size`` needs, in [height, width] order.

    The four ``bbox*`` fields are the outline's extent, cached by the server. They are what lets a
    format that cannot hold an outline still say where the animal is.
    """

    id: Optional[int] = None
    uuid: Optional[str] = None
    userDefinedKey: Optional[str] = None
    concept: Optional[str] = None
    altConcept: Optional[str] = None
    groupOf: Optional[bool] = None
    occluded: Optional[bool] = None
    observer: Optional[str] = None
    truncated: Optional[bool] = None
    maskWidth: Optional[int] = None
    maskHeight: Optional[int] = None
    rleCounts: Optional[str] = None
    bboxX: Optional[int] = None
    bboxY: Optional[int] = None
    bboxWidth: Optional[int] = None
    bboxHeight: Optional[int] = None
    reviewState: Optional[ReviewState] = None
    reviewer: Optional[str] = None
    lastReviewedTimestamp: Optional[str] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None
    annotationLicense: Optional[str] = None


class ApiKey(DTO):
    uuid: Optional[str] = None
    apiKey: Optional[str] = None


class AuthHeader(DTO, AuthBase):
    type: Optional[str] = None
    token: Optional[str] = None

    @property
    def auth_dict(self):
        return {"Authorization": "{} {}".format(self.type, self.token)}

    def __call__(self, r):
        r.headers.update(self.auth_dict)
        return r


class Authentication(DTO):
    attributes: Optional[object] = None


class BoundingBoxDTO(ABoundingBoxDTO):
    imageUuid: Optional[str] = None


class BoundingBox(DTO):
    uuid: Optional[str] = None
    id: Optional[int] = None
    userDefinedKey: Optional[str] = None
    concept: Optional[str] = None
    altConcept: Optional[str] = None
    image: Optional["Image"] = None
    groupOf: Optional[bool] = None
    height: Optional[int] = None
    occluded: Optional[bool] = None
    observer: Optional[str] = None
    truncated: Optional[bool] = None
    width: Optional[int] = None
    x: Optional[int] = None
    y: Optional[int] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None
    reviewState: Optional[ReviewState] = None
    reviewer: Optional[str] = None
    lastReviewedTimestamp: Optional[str] = None


class BoundingBoxSort(DTO):
    class Field(str, Enum):
        UUID = "UUID"
        CONCEPT = "CONCEPT"
        CREATED_AT = "CREATED_AT"
        UPDATED = "UPDATED"
        REVIEWED = "REVIEWED"
        IMAGE_URL = "IMAGE_URL"
        ROI_SIZE = "ROI_SIZE"

    class Direction(str, Enum):
        ASC = "ASC"
        DESC = "DESC"

    field: Optional[Field] = None
    direction: Optional[Direction] = None


class BoundingBoxConstraintsDTO(DTO):
    concept: Optional[str] = None
    taxaProviderName: Optional[str] = None
    contributorsEmails: Optional[List[str]] = None
    startTimestamp: Optional[str] = None
    endTimestamp: Optional[str] = None
    includeUnverified: Optional[bool] = None
    includeVerified: Optional[bool] = None
    includeRejected: Optional[bool] = None
    includeUnknown: Optional[bool] = None
    minLongitude: Optional[float] = None
    maxLongitude: Optional[float] = None
    minLatitude: Optional[float] = None
    maxLatitude: Optional[float] = None
    minDepth: Optional[float] = None
    maxDepth: Optional[float] = None
    ownerInstitutionCodes: Optional[List[str]] = None
    tagKeys: Optional[List[str]] = None
    limit: Optional[int] = None
    offset: Optional[int] = None
    sort: Optional[BoundingBoxSort] = None


class ByConceptCount(DTO):
    concept: Optional[str] = None
    count: Optional[int] = None


class ByObserverCount(DTO):
    observer: Optional[str] = None
    count: Optional[int] = None


class ByReviewerCount(DTO):
    reviewer: Optional[str] = None
    count: Optional[int] = None


class ByContributorCount(DTO):
    contributorsEmail: Optional[str] = None
    count: Optional[int] = None


class BDarwinCore(DTO):
    uuid: Optional[str] = None
    recordType: Optional[str] = None
    basisOfRecord: Optional[str] = None
    datasetID: Optional[str] = None
    recordLanguage: Optional[str] = None
    license: Optional[str] = None
    modified: Optional[str] = None
    ownerInstitutionCode: Optional[str] = None
    accessRights: Optional[str] = None
    bibliographicCitation: Optional[str] = None
    collectionCode: Optional[str] = None
    collectionID: Optional[str] = None
    dataGeneralizations: Optional[str] = None
    datasetName: Optional[str] = None
    dynamicProperties: Optional[str] = None
    informationWithheld: Optional[str] = None
    institutionCode: Optional[str] = None
    institutionID: Optional[str] = None
    recordReferences: Optional[str] = None
    rightsHolder: Optional[str] = None


class BImageSetUploadDTO(DTO):
    uuid: Optional[str] = None
    localPath: Optional[str] = None
    remoteUri: Optional[str] = None
    sha256: Optional[str] = None
    format: Optional["ImageSetUpload.UploadFormat"] = None
    contributorsEmail: Optional[str] = None
    status: Optional["ImageSetUpload.Status"] = None
    statusUpdaterEmail: Optional[str] = None
    statusUpdateTimestamp: Optional[str] = None
    rejectionReason: Optional[str] = None
    rejectionDetails: Optional[str] = None
    darwinCore: Optional[BDarwinCore] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None


class Count(DTO):
    objectType: Optional[str] = None
    count: Optional[int] = None


class DarwinCore(DTO):
    id: Optional[int] = None
    uuid: Optional[str] = None
    recordType: Optional[str] = None
    basisOfRecord: Optional[str] = None
    datasetID: Optional[str] = None
    recordLanguage: Optional[str] = None
    license: Optional[str] = None
    modified: Optional[str] = None
    ownerInstitutionCode: Optional[str] = None
    accessRights: Optional[str] = None
    bibliographicCitation: Optional[str] = None
    collectionCode: Optional[str] = None
    collectionID: Optional[str] = None
    dataGeneralizations: Optional[str] = None
    datasetName: Optional[str] = None
    dynamicProperties: Optional[str] = None
    informationWithheld: Optional[str] = None
    institutionCode: Optional[str] = None
    institutionID: Optional[str] = None
    recordReferences: Optional[str] = None
    rightsHolder: Optional[str] = None
    imageSetUpload: Optional["ImageSetUpload"] = None


class FathomnetIdAdminMutation(DTO):
    disabled: Optional[bool] = None
    expertiseRank: Optional[str] = None
    roleData: Optional[str] = None
    organization: Optional[str] = None


class FathomnetIdMutation(DTO):
    jobTitle: Optional[str] = None
    organization: Optional[str] = None
    profile: Optional[str] = None
    displayName: Optional[str] = None


class FathomnetIdentity(DTO):
    id: Optional[int] = None
    uuid: Optional[str] = None
    email: Optional[str] = None
    firebaseUid: Optional[str] = None
    roleData: Optional[str] = None
    organization: Optional[str] = None
    jobTitle: Optional[str] = None
    profile: Optional[str] = None
    apiKey: Optional[str] = None
    avatarUrl: Optional[str] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None
    disabled: Optional[bool] = None
    expertiseRank: Optional[str] = None
    displayName: Optional[str] = None
    roles: Optional[List["Roles"]] = None
    orcid: Optional[str] = None
    notificationFrequency: Optional[str] = None


class GeoImage(DTO):
    uuid: Optional[str] = None
    url: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    depthMeters: Optional[float] = None
    contributorsEmail: Optional[str] = None
    timestamp: Optional[str] = None
    valid: Optional[bool] = None
    lastValidation: Optional[str] = None


class GeoImageConstraints(DTO):
    concept: Optional[str] = None
    taxaProviderName: Optional[str] = None
    contributorsEmail: Optional[str] = None
    startTimestamp: Optional[str] = None
    endTimestamp: Optional[str] = None
    imagingTypes: Optional[List[str]] = None
    includeUnverified: Optional[bool] = None
    includeVerified: Optional[bool] = None
    minLongitude: Optional[float] = None
    maxLongitude: Optional[float] = None
    minLatitude: Optional[float] = None
    maxLatitude: Optional[float] = None
    minDepth: Optional[float] = None
    maxDepth: Optional[float] = None
    ownerInstitutionCodes: Optional[List[str]] = None
    limit: Optional[int] = None
    offset: Optional[int] = None


class GeoImageConstraintsCount(DTO):
    constraints: Optional[GeoImageConstraints] = None
    count: Optional[int] = None


class Image(DTO):
    id: Optional[int] = None
    uuid: Optional[str] = None
    url: Optional[str] = None
    valid: Optional[bool] = None
    imagingType: Optional[str] = None
    depthMeters: Optional[float] = None
    height: Optional[int] = None
    lastValidation: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude: Optional[float] = None
    salinity: Optional[float] = None
    temperatureCelsius: Optional[float] = None
    oxygenMlL: Optional[float] = None
    pressureDbar: Optional[float] = None
    mediaType: Optional[str] = None
    modified: Optional[str] = None
    sha256: Optional[str] = None
    contributorsEmail: Optional[str] = None
    timestamp: Optional[str] = None
    width: Optional[int] = None
    tags: Optional[List["Tag"]] = None
    boundingBoxes: Optional[List[BoundingBox]] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None
    imageSetUploads: Optional[List["ImageSetUpload"]] = None


class ImageSetUpload(DTO):
    class Status(Enum):
        PENDING = "PENDING"
        ACCEPTED = "ACCEPTED"
        REJECTED = "REJECTED"

    class UploadFormat(Enum):
        CSV = "CSV"
        UNSUPPORTED = "UNSUPPORTED"

    id: Optional[int] = None
    uuid: Optional[str] = None
    localPath: Optional[str] = None
    remoteUri: Optional[str] = None
    sha256: Optional[str] = None
    contributorsEmail: Optional[str] = None
    status: Optional[Status] = None
    rejectionReason: Optional[str] = None
    rejectionDetails: Optional[str] = None
    statusUpdaterEmail: Optional[str] = None
    statusUpdateTimestamp: Optional[str] = None
    format: Optional[UploadFormat] = None
    darwinCore: Optional[DarwinCore] = None
    images: Optional[List[Image]] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None


class ImageSetUploadStats(DTO):
    imageSetUploadUuid: Optional[str] = None
    imageCount: Optional[int] = None
    boundingBoxCount: Optional[int] = None
    verifiedBoundingBoxCount: Optional[int] = None


class MarineRegion(DTO):
    id: Optional[int] = None
    MRGID: Optional[int] = None
    name: Optional[str] = None
    minLatitude: Optional[float] = None
    maxLatitude: Optional[float] = None
    minLongitude: Optional[float] = None
    maxLongitude: Optional[float] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None


class Message(DTO):
    message: Optional[str] = None


class Sort(DTO):
    class Order(DTO):
        class Direction(Enum):
            ASC = "ASC"
            DESC = "DESC"

        ignoreCase: Optional[bool] = None
        direction: Optional[Direction] = None
        property: Optional[str] = None
        ascending: Optional[bool] = None

    sorted: Optional[bool] = None
    orderBy: Optional[List[Order]] = None


class Pageable(DTO):
    number: Optional[int] = None
    size: Optional[int] = None
    offset: Optional[int] = None
    sort: Optional[Sort] = None
    sorted: Optional[bool] = None

    def to_params(self) -> List[tuple]:
        """Make a list of paging parameters to be passed into a request."""
        params = []
        if self.size is not None:
            params.append(("size", self.size))
        if self.number is not None:
            params.append(("page", self.number))
        if self.sort is not None:
            for order in self.sort.orderBy:
                params.append(("sort", order.property))
        return params

    @classmethod
    def from_params(
        cls,
        size: Optional[int] = None,
        page: Optional[int] = None,
        sort_keys: Optional[List[str]] = None,
    ):
        """Make a Pageable instance from paging parameters."""
        pageable = cls()
        pageable.size = size
        pageable.number = page
        if sort_keys is not None:
            sort = Sort(orderBy=[])
            for sort_key in sort_keys:
                sort.orderBy.append(Sort.Order(property=sort_key))
            pageable.sort = sort


class Roles(Enum):
    ADMIN = "ADMIN"
    MODERATOR = "MODERATOR"
    READ = "READ"
    UNKNOWN = "UNKNOWN"
    UPDATE = "UPDATE"
    WRITE = "WRITE"


class Tag(DTO):
    uuid: Optional[str] = None
    id: Optional[int] = None
    key: Optional[str] = None
    mediaType: Optional[str] = None
    value: Optional[str] = None
    image: Optional[Image] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None


class Taxa(DTO):
    name: Optional[str] = None
    rank: Optional[str] = None


class Badge(DTO):
    name: Optional[str] = None
    since: Optional[str] = None
    data: Optional[dict] = None


class BoundingBoxCommentContent(DTO):
    text: Optional[str] = None
    alternateConcept: Optional[str] = None


class BoundingBoxComment(DTO):
    uuid: Optional[str] = None
    boundingBoxUuid: Optional[str] = None
    email: Optional[str] = None
    text: Optional[str] = None
    alternateConcept: Optional[str] = None
    flagged: Optional[bool] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None


class Topic(DTO):
    topic: Optional[str] = None
    target: Optional[str] = None
    notification: Optional[bool] = None


class Activity(DTO):
    topic: Optional[Topic] = None
    attributedTo: Optional[str] = None
    lastUpdated: Optional[str] = None
    content: Optional[str] = None
    data: Optional[dict] = None


class FollowedTopic(Topic):
    uuid: Optional[str] = None
    email: Optional[str] = None
    createdTimestamp: Optional[str] = None
    lastUpdatedTimestamp: Optional[str] = None


class WormsNode(DTO):
    name: Optional[str] = None
    rank: Optional[str] = None
    aphiaId: Optional[int] = None
    acceptedAphiaId: Optional[int] = None
    alternateNames: Optional[List[str]] = None
    children: Optional[List["WormsNode"]] = None


class WormsNames(DTO):
    aphiaId: Optional[int] = None
    name: Optional[str] = None
    acceptedName: Optional[str] = None
    alternateNames: Optional[List[str]] = None


class ImageSetUploadPosition(DTO):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    imageSetUploadUuid: Optional[str] = None


class ContributionStats(DTO):
    ownerInstitutionCode: Optional[str] = None
    totalUploads: Optional[int] = None
    totalImages: Optional[int] = None
