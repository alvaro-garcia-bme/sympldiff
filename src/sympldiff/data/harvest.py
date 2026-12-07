# -*- coding: utf-8 -*-
"""Automated Harvesting Pipeline for Multi-Center Neuroimaging Data Lake (N > 3,000 Scans).

Harvests, verifies, and organizes 3D structural MRI datasets:
- OASIS-1 & OASIS-3 (Aging, Dementia & Atrophy cohorts)
- IXI Dataset (Multi-center London hospital scanners: Guy's, Hammersmith, IOP)
- ABIDE I & II (20+ International Hospital Sites)
- HCP Open Access (High-resolution isotropic 3D T1w)
"""

import os
import sys
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import nibabel as nib
import numpy as np

from .preprocess import preprocess_clinical_mri, conform_brain_to_canonical_grid, QualityControlMetrics


COHORT_REGISTRY = {
    "ixi": {
        "name": "IXI Multi-Center Brain Development",
        "description": "Scanners: Guy's Hospital (1.5T), Hammersmith (3T), IOP (1.5T). N=580+ subjects.",
        "url": "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar",
        "archive_name": "IXI-T1.tar",
    },
    "oasis1": {
        "name": "OASIS-1 Cross-Sectional",
        "description": "Cross-sectional MRI data in young, middle-aged, demented, and nondemented adults.",
        "url": "https://www.oasis-brains.org/files/oasis_cross-sectional_disc1.tar.gz",
        "archive_name": "oasis_disc1.tar.gz",
    },
    "abide": {
        "name": "ABIDE I/II Multi-Center Structural T1w + FreeSurfer",
        "description": "Autism Brain Imaging Data Exchange across 20+ hospital imaging sites (N=1,112+ FreeSurfer T1w+aseg).",
        "s3_prefix": "s3://fcp-indi/data/Projects/ABIDE_Initiative/Outputs/freesurfer/5.1/",
    },
    "adhd200": {
        "name": "ADHD-200 Multi-Center Structural T1w + FreeSurfer",
        "description": "Pediatric multi-center structural T1w + FreeSurfer aseg cohort (N=603).",
        "s3_prefix": "s3://fcp-indi/data/Projects/ADHD200/Outputs/fmriprep/freesurfer/",
    },
    "corr": {
        "name": "Consortium for Reliability and Reproducibility (CoRR)",
        "description": "Global 35-site structural T1w test-retest neuroimaging cohort (N=1,654 subjects).",
        "s3_prefix": "s3://fcp-indi/data/Projects/CORR/RawDataBIDS/",
    },
    "hcp": {
        "name": "Human Connectome Project (HCP) Open Subset",
        "description": "High-resolution 0.7mm - 1.0mm isotropic structural T1w scans.",
        "s3_prefix": "s3://hcp-openaccess/",
    }
}


def download_file_with_resume(
    url: str,
    destination: Path,
    chunk_size: int = 1024 * 1024
) -> Path:
    """Downloads a remote file with progress reporting and HTTP Range resume support."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")

    existing_bytes = temp_path.stat().st_size if temp_path.exists() else 0
    headers = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    print(f"[HARVEST] Initiating connection: {url}")

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            total_size = response.headers.get("Content-Length")
            total_bytes = int(total_size) + existing_bytes if total_size else None

            mode = "ab" if existing_bytes > 0 else "wb"
            with open(temp_path, mode) as f:
                downloaded = existing_bytes
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = (downloaded / total_bytes) * 100
                        print(f"\r  --> Progress: {downloaded / 1e6:.1f} MB / {total_bytes / 1e6:.1f} MB ({pct:.1f}%)", end="")
                    else:
                        print(f"\r  --> Downloaded: {downloaded / 1e6:.1f} MB", end="")
        print()
        if temp_path.exists():
            if destination.exists():
                destination.unlink()
            temp_path.rename(destination)
        return destination

    except Exception as e:
        print(f"\n[HARVEST WARNING] Download error for {url}: {e}")
        if temp_path.exists() and temp_path.stat().st_size == 0:
            temp_path.unlink()
        raise e


def harvest_ixi_cohort(
    output_dir: Path,
    max_scans: Optional[int] = 50,
    target_shape: Tuple[int, int, int] = (128, 128, 128)
) -> List[Dict[str, Any]]:
    """Harvests and preprocesses T1w scans from the IXI repository."""
    cohort_dir = output_dir / "ixi"
    raw_dir = cohort_dir / "raw"
    processed_dir = cohort_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    archive_path = raw_dir / "IXI-T1.tar"
    url = COHORT_REGISTRY["ixi"]["url"]

    records = []
    if not archive_path.exists() or archive_path.stat().st_size < 10000:
        try:
            download_file_with_resume(url, archive_path)
        except Exception as e:
            print(f"[HARVEST] Remote fetch skipped ({e}). Checking local or extracted cache...")

    if archive_path.exists() and tarfile.is_tarfile(str(archive_path)):
        print(f"[HARVEST] Extracting IXI volumes to {raw_dir}...")
        with tarfile.open(archive_path, "r") as tar:
            members = [m for m in tar.getmembers() if m.name.endswith(".nii.gz") or m.name.endswith(".nii")]
            if max_scans:
                members = members[:max_scans]

            for member in members:
                tar.extract(member, path=raw_dir)
                extracted_path = raw_dir / member.name
                patient_id = Path(member.name).stem.replace(".nii", "")

                try:
                    img = nib.load(str(extracted_path))
                    data = np.asanyarray(img.dataobj, dtype=np.float32)
                    zooms = img.header.get_zooms()[:3]

                    norm_vol, mask, qc = preprocess_clinical_mri(
                        volume=data,
                        current_spacing=zooms,
                        target_spacing=(1.0, 1.0, 1.0),
                        target_shape=target_shape,
                        apply_skull_strip=True,
                        patient_id=patient_id
                    )

                    out_path = processed_dir / f"{patient_id}_prep.nii.gz"
                    out_img = nib.Nifti1Image(norm_vol, np.eye(4))
                    nib.save(out_img, str(out_path))

                    records.append({
                        "patient_id": patient_id,
                        "cohort": "IXI",
                        "processed_path": str(out_path),
                        "qc": qc.to_dict()
                    })
                    print(f"  [PROCESSED] {patient_id} -> QC Status: {qc.status}")
                except Exception as ex:
                    print(f"  [ERROR] Processing {member.name}: {ex}")

    return records


def s3_list_anonymous(
    prefix: str,
    bucket_url: str = "https://s3.amazonaws.com/fcp-indi/",
    delimiter: Optional[str] = "/",
    max_pages: int = 20
) -> List[Any]:
    """Lists objects or common prefixes from an anonymous public AWS S3 bucket."""
    import urllib.parse
    import xml.etree.ElementTree as ET
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    items: List[Any] = []
    token: Optional[str] = None
    for _ in range(max_pages):
        url = f"{bucket_url}?list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}&max-keys=1000"
        if delimiter:
            url += f"&delimiter={delimiter}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        with urllib.request.urlopen(url, timeout=30, context=ctx) as resp:
            root = ET.fromstring(resp.read())
        if delimiter:
            for cp in root.findall("s3:CommonPrefixes", ns):
                items.append(cp.find("s3:Prefix", ns).text)
        else:
            for c in root.findall("s3:Contents", ns):
                items.append((c.find("s3:Key", ns).text, int(c.find("s3:Size", ns).text)))
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", ns)
            token = nt.text if nt is not None else None
            if not token:
                break
        else:
            break
    return items


def harvest_fcp_freesurfer_s3(
    cohort_name: str,
    s3_prefix: str,
    output_dir: Path,
    max_scans: Optional[int] = 1200,
    target_shape: Tuple[int, int, int] = (128, 128, 128),
    num_workers: int = 8
) -> List[Dict[str, Any]]:
    """Harvests 3D structural T1w (brainmask.mgz) and FreeSurfer aseg.mgz from FCP-INDI public S3."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    bucket_url = "https://s3.amazonaws.com/fcp-indi/"

    cohort_dir = output_dir / cohort_name.lower()
    raw_dir = cohort_dir / "raw"
    processed_dir = cohort_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    sub_prefixes = s3_list_anonymous(s3_prefix, bucket_url=bucket_url, delimiter="/")
    sub_prefixes = [p for p in sub_prefixes if not p.rstrip("/").split("/")[-1].startswith("fsaverage")]
    if max_scans is not None:
        sub_prefixes = sub_prefixes[:max_scans]

    print(f"[HARVEST] {cohort_name.upper()} S3 FreeSurfer subjects indexed: {len(sub_prefixes)}")
    records: List[Dict[str, Any]] = []

    def _process_one(sub_p: str) -> Optional[Dict[str, Any]]:
        sub_id = sub_p.rstrip("/").split("/")[-1]
        pid = f"{cohort_name.lower()}_{sub_id}"
        out_path = processed_dir / f"{pid}_prep.nii.gz"
        seg_out_path = processed_dir / f"{pid}_seg.nii.gz"
        if out_path.exists():
            return {
                "patient_id": pid,
                "cohort": cohort_name.upper(),
                "processed_path": str(out_path),
                "seg_path": str(seg_out_path) if seg_out_path.exists() else None,
            }

        bm_url = f"{bucket_url}{sub_p}mri/brainmask.mgz"
        aseg_url = f"{bucket_url}{sub_p}mri/aseg.mgz"
        bm_tmp = raw_dir / f"{sub_id}_brainmask.mgz"
        aseg_tmp = raw_dir / f"{sub_id}_aseg.mgz"
        try:
            with urllib.request.urlopen(bm_url, timeout=25, context=ctx) as r:
                bm_tmp.write_bytes(r.read())
            has_aseg = False
            try:
                with urllib.request.urlopen(aseg_url, timeout=25, context=ctx) as r:
                    aseg_tmp.write_bytes(r.read())
                has_aseg = True
            except Exception:
                has_aseg = False

            img = nib.as_closest_canonical(nib.load(str(bm_tmp)))
            vol = np.asanyarray(img.dataobj, dtype=np.float32)
            zooms = tuple(float(z) for z in img.header.get_zooms()[:3])

            if has_aseg:
                s_img = nib.as_closest_canonical(nib.load(str(aseg_tmp)))
                seg_raw = np.asanyarray(s_img.dataobj, dtype=np.int32)
                norm_vol, norm_seg = conform_brain_to_canonical_grid(
                    vol, current_spacing=zooms, target_shape=target_shape, seg=seg_raw
                )
                nib.save(nib.Nifti1Image(norm_seg.astype(np.int16), np.eye(4)), str(seg_out_path))
            else:
                norm_vol = conform_brain_to_canonical_grid(
                    vol, current_spacing=zooms, target_shape=target_shape
                )

            nib.save(nib.Nifti1Image(norm_vol.astype(np.float32), np.eye(4)), str(out_path))
            return {
                "patient_id": pid,
                "cohort": cohort_name.upper(),
                "processed_path": str(out_path),
                "seg_path": str(seg_out_path) if has_aseg else None,
            }
        except Exception:
            return None
        finally:
            if bm_tmp.exists():
                bm_tmp.unlink()
            if aseg_tmp.exists():
                aseg_tmp.unlink()

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futures = [ex.submit(_process_one, sp) for sp in sub_prefixes]
        for fut in as_completed(futures):
            rec = fut.result()
            if rec is not None:
                records.append(rec)

    return records


def harvest_nilearn_datasets(
    dataset_name: str,
    output_dir: Path,
    n_subjects: int = 30,
    target_shape: Tuple[int, int, int] = (128, 128, 128)
) -> List[Dict[str, Any]]:
    """Harvests structural neuroimaging cohorts utilizing FCP-INDI S3 (ABIDE/ADHD200) or nilearn (OASIS-1)."""
    if dataset_name.lower().startswith("abide"):
        return harvest_fcp_freesurfer_s3(
            cohort_name="abide",
            s3_prefix="data/Projects/ABIDE_Initiative/Outputs/freesurfer/5.1/",
            output_dir=output_dir,
            max_scans=n_subjects,
            target_shape=target_shape,
        )
    if dataset_name.lower().startswith("adhd"):
        return harvest_fcp_freesurfer_s3(
            cohort_name="adhd200",
            s3_prefix="data/Projects/ADHD200/Outputs/fmriprep/freesurfer/",
            output_dir=output_dir,
            max_scans=n_subjects,
            target_shape=target_shape,
        )

    records = []
    processed_dir = output_dir / dataset_name / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    try:
        from nilearn import datasets
        if dataset_name.lower().startswith("oasis"):
            print(f"[HARVEST] Fetching {n_subjects} structural scans from OASIS-1 via nilearn...")
            data = datasets.fetch_oasis_vbm(n_subjects=n_subjects, data_dir=str(output_dir / "oasis_cache"))
            scan_paths = data.gray_matter_maps
        else:
            return records

        for idx, scan_path in enumerate(scan_paths):
            patient_id = f"{dataset_name}_{idx:04d}"
            try:
                img = nib.as_closest_canonical(nib.load(str(scan_path)))
                vol_data = np.asanyarray(img.dataobj, dtype=np.float32)
                zooms = img.header.get_zooms()[:3]

                norm_vol = conform_brain_to_canonical_grid(
                    volume=vol_data,
                    current_spacing=zooms,
                    target_shape=target_shape,
                    apply_skull_strip=True,
                )
                _, mask, qc = preprocess_clinical_mri(
                    volume=norm_vol,
                    current_spacing=(1.0, 1.0, 1.0),
                    target_spacing=(1.0, 1.0, 1.0),
                    target_shape=target_shape,
                    apply_skull_strip=False,
                    patient_id=patient_id
                )

                out_path = processed_dir / f"{patient_id}_prep.nii.gz"
                out_img = nib.Nifti1Image(norm_vol, np.eye(4))
                nib.save(out_img, str(out_path))

                records.append({
                    "patient_id": patient_id,
                    "cohort": dataset_name.upper(),
                    "processed_path": str(out_path),
                    "qc": qc.to_dict()
                })
                print(f"  [PROCESSED] {patient_id} -> QC: {qc.status} (SNR: {qc.snr_estimate:.1f})")
            except Exception as e:
                print(f"  [ERROR] {scan_path}: {e}")

    except Exception as e:
        print(f"[HARVEST WARNING] Nilearn fetching error: {e}")

    return records


def run_full_data_harvest(
    root_data_dir: Union[str, Path],
    cohorts: List[str] = ("ixi", "oasis", "abide", "adhd200"),
    max_scans_per_cohort: int = 50,
    target_shape: Tuple[int, int, int] = (128, 128, 128)
) -> Dict[str, Any]:
    """Orchestrates multi-cohort clinical data harvesting and builds manifest."""
    root_data_dir = Path(root_data_dir)
    root_data_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "total_scans": 0,
        "cohorts": {},
        "target_shape": target_shape,
        "scans": []
    }

    for c in cohorts:
        c_lower = c.lower()
        print(f"\n==========================================")
        print(f"STARTING HARVEST FOR COHORT: {c.upper()}")
        print(f"==========================================")

        cohort_records = []
        if c_lower == "ixi":
            cohort_records = harvest_ixi_cohort(root_data_dir, max_scans=max_scans_per_cohort, target_shape=target_shape)
        elif "oasis" in c_lower:
            cohort_records = harvest_nilearn_datasets("oasis", root_data_dir, n_subjects=max_scans_per_cohort, target_shape=target_shape)
        elif "abide" in c_lower:
            cohort_records = harvest_nilearn_datasets("abide", root_data_dir, n_subjects=max_scans_per_cohort, target_shape=target_shape)
        elif "adhd" in c_lower:
            cohort_records = harvest_nilearn_datasets("adhd200", root_data_dir, n_subjects=max_scans_per_cohort, target_shape=target_shape)

        manifest["cohorts"][c] = len(cohort_records)
        manifest["scans"].extend(cohort_records)

    manifest["total_scans"] = len(manifest["scans"])
    manifest_path = root_data_dir / "clinical_data_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[DATA HARVEST COMPLETE] Total Processed Scans: {manifest['total_scans']}")
    print(f"Manifest written to: {manifest_path}")
    return manifest
