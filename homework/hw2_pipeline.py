from __future__ import annotations

import html
import json
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = REPO_ROOT / "dataset" / "hpatches_sequences"
SEQUENCE_ROOT = DATASET_ROOT / "hpatches-sequences-release"
FIGURE_ROOT = REPO_ROOT / "figures" / "hw2"
RESULTS_JSON = FIGURE_ROOT / "hw2_results.json"
ARCHIVE_URL = (
    "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/"
    "hpatches-sequences-release.zip"
)
ARCHIVE_NAME = "hpatches-sequences-release.zip"
RANDOM_SEED = 531

# The five image pairs are fixed so the notebook and report always evaluate
# the same illumination and viewpoint conditions.
PAIR_SPECS: list[dict[str, Any]] = [
    {
        "pair_id": "P1",
        "sequence": "i_table",
        "reference_index": 1,
        "target_index": 3,
        "category": "illumination",
        "difficulty": "moderate",
        "notes": "Indoor scene with mild lighting change and strong textured edges.",
    },
    {
        "pair_id": "P2",
        "sequence": "i_nescafe",
        "reference_index": 1,
        "target_index": 5,
        "category": "illumination",
        "difficulty": "hard",
        "notes": "Packaging scene with strong brightness variation and repeated text.",
    },
    {
        "pair_id": "P3",
        "sequence": "i_fog",
        "reference_index": 1,
        "target_index": 6,
        "category": "illumination",
        "difficulty": "very hard",
        "notes": "Low-contrast outdoor scene chosen to stress detector repeatability.",
    },
    {
        "pair_id": "P4",
        "sequence": "v_churchill",
        "reference_index": 1,
        "target_index": 4,
        "category": "viewpoint",
        "difficulty": "moderate",
        "notes": "Planar facade with noticeable but recoverable viewpoint change.",
    },
    {
        "pair_id": "P5",
        "sequence": "v_wormhole",
        "reference_index": 1,
        "target_index": 6,
        "category": "viewpoint",
        "difficulty": "very hard",
        "notes": "Extreme perspective change selected as an expected failure case.",
    },
]

DETECTOR_CONFIGS: dict[str, dict[str, Any]] = {
    "SIFT": {
        "nfeatures": 2000,
        # Lowe's original paper popularized 0.75 for SIFT; keeping it here
        # preserves discriminative matches without being overly aggressive.
        "ratio_threshold": 0.75,
        "norm": cv2.NORM_L2,
    },
    "ORB": {
        "nfeatures": 2000,
        # Binary descriptors are less separated in distance space, so ORB
        # usually benefits from a slightly looser ratio threshold.
        "ratio_threshold": 0.85,
        "norm": cv2.NORM_HAMMING,
    },
}

RANSAC_CONFIG = {
    # HPatches ground-truth homographies are accurate, so a 3 px threshold is
    # tight enough to reject outliers while tolerating detector localization
    # noise and interpolation effects.
    "reproj_threshold": 3.0,
    "max_iterations": 4000,
    "confidence": 0.995,
}


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    sequence: str
    reference_index: int
    target_index: int
    category: str
    difficulty: str
    notes: str


@dataclass
class ExperimentResult:
    pair_id: str
    detector: str
    sequence: str
    category: str
    difficulty: str
    reference_index: int
    target_index: int
    reference_keypoints: int
    target_keypoints: int
    raw_match_count: int
    total_matches: int
    inlier_count: int
    inlier_ratio: float
    mean_reprojection_error: float | None
    corner_transfer_error: float | None
    homography_found: bool
    status: str
    notes: str
    ratio_threshold: float
    ransac_reproj_threshold: float


def get_pair_specs() -> list[PairSpec]:
    return [PairSpec(**spec) for spec in PAIR_SPECS]


def _download_with_progress(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        total = response.length or 0
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                progress = downloaded / total * 100.0
                print(
                    f"\rDownloaded {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB "
                    f"({progress:5.1f}%)",
                    end="",
                    flush=True,
                )
        if total:
            print()


def ensure_hpatches_dataset(force_download: bool = False) -> Path:
    if SEQUENCE_ROOT.exists() and not force_download:
        return SEQUENCE_ROOT

    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    archive_path = DATASET_ROOT / ARCHIVE_NAME

    if force_download and archive_path.exists():
        archive_path.unlink()
    if force_download and SEQUENCE_ROOT.exists():
        shutil.rmtree(SEQUENCE_ROOT)

    if not archive_path.exists():
        print("Downloading HPatches full-sequence archive (~1.3 GB).")
        _download_with_progress(ARCHIVE_URL, archive_path)

    print("Extracting HPatches archive...")
    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(DATASET_ROOT)

    return SEQUENCE_ROOT


def load_image(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return image_bgr, image_gray


def _homography_candidates(sequence_dir: Path, reference_index: int, target_index: int) -> list[Path]:
    return [
        sequence_dir / f"H_{reference_index}_{target_index}",
        sequence_dir / f"H_{reference_index}_{target_index}.txt",
        sequence_dir / f"H_ref_{target_index - 1}",
        sequence_dir / f"H_ref_{target_index}",
        sequence_dir / f"H_ref_{target_index}.txt",
    ]


def load_ground_truth_homography(
    sequence_dir: Path, reference_index: int, target_index: int
) -> np.ndarray:
    for candidate in _homography_candidates(sequence_dir, reference_index, target_index):
        if candidate.exists():
            return np.loadtxt(candidate)
    raise FileNotFoundError(
        "Ground-truth homography not found. Checked: "
        + ", ".join(str(path.name) for path in _homography_candidates(sequence_dir, reference_index, target_index))
    )


def load_pair_data(spec: PairSpec) -> dict[str, Any]:
    dataset_dir = ensure_hpatches_dataset()
    sequence_dir = dataset_dir / spec.sequence
    ref_path = sequence_dir / f"{spec.reference_index}.ppm"
    tgt_path = sequence_dir / f"{spec.target_index}.ppm"
    reference_bgr, reference_gray = load_image(ref_path)
    target_bgr, target_gray = load_image(tgt_path)
    homography_gt = load_ground_truth_homography(
        sequence_dir, spec.reference_index, spec.target_index
    )
    return {
        "sequence_dir": sequence_dir,
        "reference_bgr": reference_bgr,
        "reference_gray": reference_gray,
        "target_bgr": target_bgr,
        "target_gray": target_gray,
        "homography_gt": homography_gt,
    }


def create_detector(detector_name: str) -> cv2.Feature2D:
    config = DETECTOR_CONFIGS[detector_name]
    if detector_name == "SIFT":
        return cv2.SIFT_create(nfeatures=config["nfeatures"])
    if detector_name == "ORB":
        return cv2.ORB_create(
            nfeatures=config["nfeatures"],
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=20,
        )
    raise ValueError(f"Unsupported detector: {detector_name}")


def detect_and_describe(
    image_gray: np.ndarray, detector_name: str
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    detector = create_detector(detector_name)
    keypoints, descriptors = detector.detectAndCompute(image_gray, None)
    if keypoints is None:
        keypoints = []
    return keypoints, descriptors


def match_descriptors(
    descriptors_a: np.ndarray | None, descriptors_b: np.ndarray | None, detector_name: str
) -> dict[str, list[cv2.DMatch]]:
    if descriptors_a is None or descriptors_b is None:
        return {"raw_matches": [], "filtered_matches": []}

    config = DETECTOR_CONFIGS[detector_name]
    matcher = cv2.BFMatcher(config["norm"], crossCheck=False)
    raw_matches = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    raw_best_matches: list[cv2.DMatch] = []
    filtered_matches: list[cv2.DMatch] = []
    ratio_threshold = config["ratio_threshold"]
    for neighbors in raw_matches:
        if not neighbors:
            continue
        raw_best_matches.append(neighbors[0])
        if len(neighbors) < 2:
            continue
        best, second_best = neighbors
        if best.distance < ratio_threshold * second_best.distance:
            filtered_matches.append(best)
    raw_best_matches.sort(key=lambda match: match.distance)
    filtered_matches.sort(key=lambda match: match.distance)
    return {"raw_matches": raw_best_matches, "filtered_matches": filtered_matches}


def matches_to_points(
    keypoints_a: list[cv2.KeyPoint],
    keypoints_b: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
) -> tuple[np.ndarray, np.ndarray]:
    points_a = np.float32([keypoints_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    points_b = np.float32([keypoints_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    return points_a, points_b


def project_points(points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    projected = cv2.perspectiveTransform(points_xy.reshape(-1, 1, 2).astype(np.float32), homography)
    return projected.reshape(-1, 2)


def mean_reprojection_error(
    points_a: np.ndarray, points_b: np.ndarray, homography: np.ndarray
) -> float:
    projected = project_points(points_a.reshape(-1, 2), homography)
    errors = np.linalg.norm(projected - points_b.reshape(-1, 2), axis=1)
    return float(np.mean(errors))


def image_corners(image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape[:2]
    return np.float32(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
        ]
    )


def corner_transfer_error(
    image_shape: tuple[int, int], estimated_h: np.ndarray, ground_truth_h: np.ndarray
) -> float:
    corners = image_corners(image_shape)
    estimated_corners = project_points(corners, estimated_h)
    ground_truth_corners = project_points(corners, ground_truth_h)
    return float(np.mean(np.linalg.norm(estimated_corners - ground_truth_corners, axis=1)))


def estimate_homography(
    keypoints_a: list[cv2.KeyPoint],
    keypoints_b: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    reproj_threshold: float | None = None,
    method: int = cv2.RANSAC,
    max_iterations: int | None = None,
    confidence: float | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if len(matches) < 4:
        return None, None
    points_a, points_b = matches_to_points(keypoints_a, keypoints_b, matches)
    if method == 0:
        homography, inlier_mask = cv2.findHomography(points_a, points_b, method=0)
    else:
        homography, inlier_mask = cv2.findHomography(
            points_a,
            points_b,
            method=method,
            ransacReprojThreshold=(
                RANSAC_CONFIG["reproj_threshold"] if reproj_threshold is None else reproj_threshold
            ),
            maxIters=RANSAC_CONFIG["max_iterations"] if max_iterations is None else max_iterations,
            confidence=RANSAC_CONFIG["confidence"] if confidence is None else confidence,
        )
    return homography, inlier_mask


def _as_inlier_matches(matches: list[cv2.DMatch], inlier_mask: np.ndarray | None) -> list[cv2.DMatch]:
    if inlier_mask is None:
        return []
    mask = inlier_mask.ravel().astype(bool)
    return [match for match, keep in zip(matches, mask, strict=True) if keep]


def prepare_pair_evaluation(spec: PairSpec, detector_name: str) -> dict[str, Any]:
    pair_data = load_pair_data(spec)
    kp_a, desc_a = detect_and_describe(pair_data["reference_gray"], detector_name)
    kp_b, desc_b = detect_and_describe(pair_data["target_gray"], detector_name)
    match_bundle = match_descriptors(desc_a, desc_b, detector_name)
    return {
        "pair_data": pair_data,
        "keypoints_a": kp_a,
        "keypoints_b": kp_b,
        "descriptors_a": desc_a,
        "descriptors_b": desc_b,
        "raw_matches": match_bundle["raw_matches"],
        "matches": match_bundle["filtered_matches"],
    }


def evaluate_pair(spec: PairSpec, detector_name: str) -> dict[str, Any]:
    prepared = prepare_pair_evaluation(spec, detector_name)
    pair_data = prepared["pair_data"]
    kp_a = prepared["keypoints_a"]
    kp_b = prepared["keypoints_b"]
    raw_matches = prepared["raw_matches"]
    matches = prepared["matches"]
    homography_est, inlier_mask = estimate_homography(kp_a, kp_b, matches)

    inlier_matches = _as_inlier_matches(matches, inlier_mask)
    homography_found = homography_est is not None and inlier_mask is not None

    if homography_found and inlier_matches:
        inlier_points_a, inlier_points_b = matches_to_points(kp_a, kp_b, inlier_matches)
        reprojection_error = mean_reprojection_error(
            inlier_points_a, inlier_points_b, homography_est
        )
        cte = corner_transfer_error(
            pair_data["reference_gray"].shape,
            homography_est,
            pair_data["homography_gt"],
        )
        status = "success"
    else:
        reprojection_error = None
        cte = None
        status = "failed" if len(matches) >= 4 else "insufficient_matches"

    metrics = ExperimentResult(
        pair_id=spec.pair_id,
        detector=detector_name,
        sequence=spec.sequence,
        category=spec.category,
        difficulty=spec.difficulty,
        reference_index=spec.reference_index,
        target_index=spec.target_index,
        reference_keypoints=len(kp_a),
        target_keypoints=len(kp_b),
        raw_match_count=len(raw_matches),
        total_matches=len(matches),
        inlier_count=len(inlier_matches),
        inlier_ratio=(len(inlier_matches) / len(matches) * 100.0) if matches else 0.0,
        mean_reprojection_error=reprojection_error,
        corner_transfer_error=cte,
        homography_found=homography_found,
        status=status,
        notes=spec.notes,
        ratio_threshold=DETECTOR_CONFIGS[detector_name]["ratio_threshold"],
        ransac_reproj_threshold=RANSAC_CONFIG["reproj_threshold"],
    )

    return {
        "spec": spec,
        "metrics": metrics,
        "pair_data": pair_data,
        "keypoints_a": kp_a,
        "keypoints_b": kp_b,
        "raw_matches": raw_matches,
        "matches": matches,
        "inlier_matches": inlier_matches,
        "homography_est": homography_est,
        "inlier_mask": inlier_mask,
    }


def evaluate_direct_homography_baseline(spec: PairSpec, detector_name: str) -> dict[str, Any]:
    prepared = prepare_pair_evaluation(spec, detector_name)
    pair_data = prepared["pair_data"]
    kp_a = prepared["keypoints_a"]
    kp_b = prepared["keypoints_b"]
    matches = prepared["matches"]
    homography_est, _ = estimate_homography(kp_a, kp_b, matches, method=0)

    if homography_est is not None and len(matches) >= 4:
        points_a, points_b = matches_to_points(kp_a, kp_b, matches)
        reprojection_error = mean_reprojection_error(points_a, points_b, homography_est)
        cte = corner_transfer_error(
            pair_data["reference_gray"].shape,
            homography_est,
            pair_data["homography_gt"],
        )
        status = "success"
    else:
        reprojection_error = None
        cte = None
        status = "failed"

    return {
        "pair_id": spec.pair_id,
        "detector": detector_name,
        "filtered_match_count": len(matches),
        "mean_reprojection_error": reprojection_error,
        "corner_transfer_error": cte,
        "status": status,
    }


def evaluate_ransac_threshold_sweep(
    spec: PairSpec,
    detector_name: str,
    thresholds: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0),
) -> list[dict[str, Any]]:
    prepared = prepare_pair_evaluation(spec, detector_name)
    pair_data = prepared["pair_data"]
    kp_a = prepared["keypoints_a"]
    kp_b = prepared["keypoints_b"]
    matches = prepared["matches"]
    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        homography_est, inlier_mask = estimate_homography(
            kp_a,
            kp_b,
            matches,
            reproj_threshold=threshold,
        )
        inlier_matches = _as_inlier_matches(matches, inlier_mask)
        if homography_est is not None and inlier_matches:
            points_a, points_b = matches_to_points(kp_a, kp_b, inlier_matches)
            reprojection_error = mean_reprojection_error(points_a, points_b, homography_est)
            cte = corner_transfer_error(
                pair_data["reference_gray"].shape,
                homography_est,
                pair_data["homography_gt"],
            )
            status = "success"
        else:
            reprojection_error = None
            cte = None
            status = "failed"

        rows.append(
            {
                "pair_id": spec.pair_id,
                "sequence": spec.sequence,
                "detector": detector_name,
                "threshold": threshold,
                "filtered_match_count": len(matches),
                "inlier_count": len(inlier_matches),
                "inlier_ratio": (len(inlier_matches) / len(matches) * 100.0) if matches else 0.0,
                "mean_reprojection_error": reprojection_error,
                "corner_transfer_error": cte,
                "status": status,
            }
        )
    return rows


def build_ablation_bundle(
    detectors: tuple[str, ...] = ("SIFT", "ORB"),
    thresholds: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0),
) -> dict[str, Any]:
    pair_specs = get_pair_specs()
    representative_pairs = [spec for spec in pair_specs if spec.pair_id in {"P4", "P5"}]
    filtered_pairs = [spec for spec in pair_specs if spec.pair_id in {"P2", "P5"}]

    raw_vs_filtered = []
    direct_baseline = []
    threshold_sweeps = []

    for spec in filtered_pairs:
        for detector_name in detectors:
            result = evaluate_pair(spec, detector_name)
            raw_vs_filtered.append(
                {
                    "pair_id": spec.pair_id,
                    "sequence": spec.sequence,
                    "detector": detector_name,
                    "raw_match_count": result["metrics"].raw_match_count,
                    "filtered_match_count": result["metrics"].total_matches,
                    "retention_ratio": (
                        result["metrics"].total_matches / result["metrics"].raw_match_count * 100.0
                    )
                    if result["metrics"].raw_match_count
                    else 0.0,
                }
            )
            direct_baseline.append(evaluate_direct_homography_baseline(spec, detector_name))

    for spec in representative_pairs:
        for detector_name in detectors:
            threshold_sweeps.extend(
                evaluate_ransac_threshold_sweep(spec, detector_name, thresholds=thresholds)
            )

    return {
        "raw_vs_filtered": raw_vs_filtered,
        "direct_baseline": direct_baseline,
        "threshold_sweeps": threshold_sweeps,
    }


def run_benchmark(detectors: tuple[str, ...] = ("SIFT", "ORB")) -> dict[str, Any]:
    np.random.seed(RANDOM_SEED)
    results: list[dict[str, Any]] = []
    for spec in get_pair_specs():
        for detector_name in detectors:
            results.append(evaluate_pair(spec, detector_name))
    return {
        "seed": RANDOM_SEED,
        "pair_specs": [asdict(spec) for spec in get_pair_specs()],
        "results": results,
    }


def _to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_figure(fig: plt.Figure, relative_path: str, dpi: int = 180) -> Path:
    output_path = FIGURE_ROOT / relative_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_keypoints(
    image_bgr: np.ndarray, keypoints: list[cv2.KeyPoint], title: str, max_points: int = 400
) -> plt.Figure:
    subset = keypoints[:max_points]
    visualization = cv2.drawKeypoints(
        image_bgr,
        subset,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(_to_bgr(visualization))
    ax.set_title(title)
    ax.axis("off")
    return fig


def plot_matches(
    image_a_bgr: np.ndarray,
    image_b_bgr: np.ndarray,
    keypoints_a: list[cv2.KeyPoint],
    keypoints_b: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    title: str,
    max_matches: int = 60,
) -> plt.Figure:
    subset = matches[:max_matches]
    drawn = cv2.drawMatches(
        image_a_bgr,
        keypoints_a,
        image_b_bgr,
        keypoints_b,
        subset,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(_to_bgr(drawn))
    ax.set_title(title)
    ax.axis("off")
    return fig


def plot_ransac_threshold_sweep(records: list[dict[str, Any]], title: str) -> plt.Figure:
    thresholds = [record["threshold"] for record in records]
    inlier_ratios = [record["inlier_ratio"] for record in records]
    corner_errors = [
        np.nan if record["corner_transfer_error"] is None else record["corner_transfer_error"]
        for record in records
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(thresholds, inlier_ratios, marker="o")
    axes[0].set_xlabel("RANSAC reprojection threshold (px)")
    axes[0].set_ylabel("Inlier ratio (%)")
    axes[0].set_title("Inlier ratio sensitivity")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(thresholds, corner_errors, marker="o")
    axes[1].set_xlabel("RANSAC reprojection threshold (px)")
    axes[1].set_ylabel("Corner transfer error (px)")
    axes[1].set_title("Localization error sensitivity")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title)
    return fig


def plot_localization(
    reference_bgr: np.ndarray,
    target_bgr: np.ndarray,
    estimated_h: np.ndarray | None,
    ground_truth_h: np.ndarray,
    title: str,
) -> plt.Figure:
    reference_corners = image_corners(reference_bgr.shape)
    estimated_overlay = target_bgr.copy()
    ground_truth_overlay = target_bgr.copy()

    if estimated_h is not None:
        estimated_corners = project_points(reference_corners, estimated_h).astype(np.int32)
        cv2.polylines(
            estimated_overlay,
            [estimated_corners.reshape(-1, 1, 2)],
            isClosed=True,
            color=(0, 255, 0),
            thickness=3,
        )

    ground_truth_corners = project_points(reference_corners, ground_truth_h).astype(np.int32)
    cv2.polylines(
        ground_truth_overlay,
        [ground_truth_corners.reshape(-1, 1, 2)],
        isClosed=True,
        color=(255, 0, 0),
        thickness=2,
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(_to_bgr(reference_bgr))
    axes[0].set_title("Reference image")
    axes[1].imshow(_to_bgr(estimated_overlay))
    axes[1].set_title("Estimated localization")
    axes[2].imshow(_to_bgr(ground_truth_overlay))
    axes[2].set_title("Ground-truth polygon")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    return fig


def metrics_records(results_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for result in results_bundle["results"]:
        metrics: ExperimentResult = result["metrics"]
        record = asdict(metrics)
        if record["mean_reprojection_error"] is not None:
            record["mean_reprojection_error"] = round(record["mean_reprojection_error"], 3)
        if record["corner_transfer_error"] is not None:
            record["corner_transfer_error"] = round(record["corner_transfer_error"], 3)
        record["inlier_ratio"] = round(record["inlier_ratio"], 2)
        records.append(record)
    return records


def summarize_by_detector(results_bundle: dict[str, Any]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for detector_name in DETECTOR_CONFIGS:
        detector_records = [
            record
            for record in metrics_records(results_bundle)
            if record["detector"] == detector_name
        ]
        if not detector_records:
            continue
        summary[detector_name] = {
            "mean_matches": float(
                np.mean([record["total_matches"] for record in detector_records])
            ),
            "mean_inlier_count": float(
                np.mean([record["inlier_count"] for record in detector_records])
            ),
            "mean_inlier_ratio": float(
                np.mean([record["inlier_ratio"] for record in detector_records])
            ),
            "mean_reprojection_error": float(
                np.mean(
                    [
                        record["mean_reprojection_error"]
                        for record in detector_records
                        if record["mean_reprojection_error"] is not None
                    ]
                )
            ),
        }
    return summary


def detector_comparison_table_html(results_bundle: dict[str, Any]) -> str:
    columns = [
        "pair_id",
        "sequence",
        "category",
        "difficulty",
        "detector",
        "total_matches",
        "inlier_count",
        "inlier_ratio",
        "mean_reprojection_error",
    ]
    rows = metrics_records(results_bundle)
    rows.sort(key=lambda row: (row["pair_id"], row["detector"]))

    header_cells = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body_rows = []
    for row in rows:
        body_cells = "".join(
            f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns
        )
        body_rows.append(f"<tr>{body_cells}</tr>")

    return (
        "<table>"
        "<thead><tr>"
        f"{header_cells}"
        "</tr></thead>"
        "<tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )


def export_results_json(results_bundle: dict[str, Any], destination: Path = RESULTS_JSON) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    ablations = build_ablation_bundle()
    serializable = {
        "seed": results_bundle["seed"],
        "pair_specs": results_bundle["pair_specs"],
        "metrics": metrics_records(results_bundle),
        "summary": summarize_by_detector(results_bundle),
        "ablations": ablations,
    }
    destination.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return destination


def render_core_figures(results_bundle: dict[str, Any]) -> dict[str, Path]:
    outputs: dict[str, Path] = {}

    first_sift = next(
        result
        for result in results_bundle["results"]
        if result["spec"].pair_id == "P1" and result["metrics"].detector == "SIFT"
    )
    outputs["p1_sift_keypoints_ref"] = save_figure(
        plot_keypoints(
            first_sift["pair_data"]["reference_bgr"],
            first_sift["keypoints_a"],
            "SIFT keypoints on HPatches pair P1 reference image",
        ),
        "p1_sift_keypoints_reference.png",
    )
    outputs["p1_orb_keypoints_ref"] = save_figure(
        plot_keypoints(
            next(
                result
                for result in results_bundle["results"]
                if result["spec"].pair_id == "P1" and result["metrics"].detector == "ORB"
            )["pair_data"]["reference_bgr"],
            next(
                result
                for result in results_bundle["results"]
                if result["spec"].pair_id == "P1" and result["metrics"].detector == "ORB"
            )["keypoints_a"],
            "ORB keypoints on HPatches pair P1 reference image",
        ),
        "p1_orb_keypoints_reference.png",
    )

    p2_orb = next(
        result
        for result in results_bundle["results"]
        if result["spec"].pair_id == "P2" and result["metrics"].detector == "ORB"
    )
    outputs["p2_orb_raw_matches"] = save_figure(
        plot_matches(
            p2_orb["pair_data"]["reference_bgr"],
            p2_orb["pair_data"]["target_bgr"],
            p2_orb["keypoints_a"],
            p2_orb["keypoints_b"],
            p2_orb["raw_matches"],
            "P2: ORB raw nearest-neighbor matches",
        ),
        "p2_orb_raw_matches.png",
    )
    outputs["p2_orb_filtered_matches"] = save_figure(
        plot_matches(
            p2_orb["pair_data"]["reference_bgr"],
            p2_orb["pair_data"]["target_bgr"],
            p2_orb["keypoints_a"],
            p2_orb["keypoints_b"],
            p2_orb["matches"],
            "P2: ORB ratio-filtered matches",
        ),
        "p2_orb_filtered_matches.png",
    )

    for pair_id, detector_name in [("P4", "SIFT"), ("P5", "SIFT"), ("P5", "ORB")]:
        result = next(
            entry
            for entry in results_bundle["results"]
            if entry["spec"].pair_id == pair_id and entry["metrics"].detector == detector_name
        )
        outputs[f"{pair_id.lower()}_{detector_name.lower()}_inliers"] = save_figure(
            plot_matches(
                result["pair_data"]["reference_bgr"],
                result["pair_data"]["target_bgr"],
                result["keypoints_a"],
                result["keypoints_b"],
                result["inlier_matches"] or result["matches"],
                f"{pair_id}: {detector_name} inlier visualization",
            ),
            f"{pair_id.lower()}_{detector_name.lower()}_matches.png",
        )
        outputs[f"{pair_id.lower()}_{detector_name.lower()}_localization"] = save_figure(
            plot_localization(
                result["pair_data"]["reference_bgr"],
                result["pair_data"]["target_bgr"],
                result["homography_est"],
                result["pair_data"]["homography_gt"],
                f"{pair_id}: {detector_name} planar object localization",
            ),
            f"{pair_id.lower()}_{detector_name.lower()}_localization.png",
        )

    for pair_id, detector_name in [("P4", "SIFT"), ("P5", "ORB")]:
        spec = next(spec for spec in get_pair_specs() if spec.pair_id == pair_id)
        sweep_records = evaluate_ransac_threshold_sweep(spec, detector_name)
        outputs[f"{pair_id.lower()}_{detector_name.lower()}_threshold_sweep"] = save_figure(
            plot_ransac_threshold_sweep(
                sweep_records,
                f"{pair_id}: {detector_name} RANSAC threshold sweep",
            ),
            f"{pair_id.lower()}_{detector_name.lower()}_threshold_sweep.png",
        )

    return outputs


def failure_cases(results_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    records = metrics_records(results_bundle)
    return sorted(
        [
            record
            for record in records
            if (record["status"] != "success")
            or (record["inlier_ratio"] < 25.0)
            or (
                record["mean_reprojection_error"] is not None
                and record["mean_reprojection_error"] > 2.5
            )
        ],
        key=lambda record: (record["status"], record["inlier_ratio"]),
    )


def best_localization_case(results_bundle: dict[str, Any], detector_name: str = "SIFT") -> dict[str, Any]:
    detector_results = [
        result
        for result in results_bundle["results"]
        if result["metrics"].detector == detector_name
        and result["metrics"].homography_found
        and result["metrics"].corner_transfer_error is not None
    ]
    return min(detector_results, key=lambda result: result["metrics"].corner_transfer_error)


def worst_localization_case(results_bundle: dict[str, Any], detector_name: str = "SIFT") -> dict[str, Any]:
    detector_results = [
        result
        for result in results_bundle["results"]
        if result["metrics"].detector == detector_name
        and result["metrics"].homography_found
        and result["metrics"].corner_transfer_error is not None
    ]
    return max(detector_results, key=lambda result: result["metrics"].corner_transfer_error)


def run_full_pipeline(render_figures: bool = True) -> dict[str, Any]:
    results_bundle = run_benchmark()
    export_results_json(results_bundle)
    if render_figures:
        render_core_figures(results_bundle)
    return results_bundle


def main() -> None:
    results_bundle = run_full_pipeline(render_figures=True)
    print("Completed benchmark on fixed HPatches subset.")
    print(json.dumps(summarize_by_detector(results_bundle), indent=2))


if __name__ == "__main__":
    main()
