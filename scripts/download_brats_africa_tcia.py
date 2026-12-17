"""Official TCIA BraTS-Africa Step 0 downloader via IBM Aspera Connect local daemon.

Source:  https://www.cancerimagingarchive.net/collection/brats-africa/
DOI:     10.7937/v8h6-8x67
License: CC BY 4.0
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

FASPEX_CONTEXT = {
    "resource": "packages",
    "type": "external_download_package",
    "id": "948",
    "passcode": "98635e0df7775d45bfe4669ac4063fb712543257",
    "package_id": "948",
    "email": "help@cancerimagingarchive.net",
}

HTTP_URI_FILE = Path.home() / ".aspera" / "connect" / "var" / "run" / "http.uri"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_faspex_transfer_spec() -> tuple[dict[str, Any], dict[str, Any]]:
    state = base64.b64encode(json.dumps(FASPEX_CONTEXT).encode("utf-8")).decode("utf-8")
    sess = requests.Session()
    auth_url = (
        "https://faspex.cancerimagingarchive.net/aspera/faspex/auth/authorize_public_link"
        "?response_type=code"
        "&client_id=ff9aa63a-72e1-436f-82ef-5677eb1f7aee"
        "&redirect_uri=https://faspex.cancerimagingarchive.net/aspera/faspex/token"
        f"&state={urllib.parse.quote(state)}"
    )
    r1 = sess.get(auth_url, allow_redirects=False, timeout=30)
    r1.raise_for_status()
    code = urllib.parse.parse_qs(urllib.parse.urlparse(r1.headers["Location"]).query)["code"][0]
    r2 = sess.post(
        "https://faspex.cancerimagingarchive.net/aspera/faspex/auth/token",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "client_id": "ff9aa63a-72e1-436f-82ef-5677eb1f7aee",
            "redirect_uri": "https://faspex.cancerimagingarchive.net/aspera/faspex/token",
        },
        timeout=30,
    )
    r2.raise_for_status()
    tok = r2.json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    pkg = sess.get(
        "https://faspex.cancerimagingarchive.net/aspera/faspex/api/v5/packages/948",
        headers=hdr,
        timeout=30,
    )
    pkg.raise_for_status()

    ts = sess.post(
        "https://faspex.cancerimagingarchive.net/aspera/faspex/api/v5/packages/948/transfer_spec/download"
        "?transfer_type=connect&type=received",
        headers=hdr,
        timeout=60,
    )
    ts.raise_for_status()
    return pkg.json(), ts.json()


def get_connect_info() -> tuple[str, str]:
    if not HTTP_URI_FILE.exists():
        raise FileNotFoundError(
            f"Aspera Connect daemon http.uri not found at {HTTP_URI_FILE}. Start ~/.aspera/connect/bin/asperaconnect first."
        )
    lines = HTTP_URI_FILE.read_text(encoding="utf-8").strip().splitlines()
    base = lines[0].strip().rstrip("/")
    app_id = lines[1].strip() if len(lines) > 1 else ""
    return base, app_id


def main() -> None:
    dest_dir = Path("/home/janani/Projects/Neuroverse/dataset/external/brats_africa/raw")
    dest_dir.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(dest_dir).free / (1024**3)
    if free_gb < 10.0:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB < 10.0 GB")

    connect_url, app_id = get_connect_info()
    pkg_meta, ts = fetch_faspex_transfer_spec()
    req_id = f"neuroverse-brats-africa-{int(time.time())}"
    ts["resume"] = "sparse_checksum"

    # Check if a PKG - BraTS-Africa transfer is already active or completed in this daemon
    r_pre = requests.post(
        f"{connect_url}/v5/connect/transfers/activity",
        json={"aspera_connect_settings": {"app_id": app_id}},
        headers={"Content-Type": "application/json", "Origin": "https://faspex.cancerimagingarchive.net"},
        timeout=30,
    )
    r_pre.raise_for_status()
    existing = None
    for tr in r_pre.json().get("transfers", []):
        st = str(tr.get("status", "")).lower()
        if tr.get("title") == "PKG - BraTS-Africa" and st in ("initiating", "running", "queued", "completed", "finished"):
            existing = tr
            break

    transfer_uuid = None
    if existing is not None:
        transfer_uuid = existing.get("uuid")
        req_id = existing.get("transfer_spec", {}).get("tags", {}).get("aspera", {}).get("aspera_connect_settings", {}).get("request_id") or req_id
        print(f"Attaching to existing TCIA Package 948 transfer {transfer_uuid} (status={existing.get('status')})")
    else:
        payload = {
            "aspera_connect_settings": {
                "app_id": app_id,
                "allow_dialogs": False,
                "request_id": req_id,
            },
            "transfer_specs": [
                {
                    "transfer_spec": ts,
                    "aspera_connect_settings": {
                        "app_id": app_id,
                        "allow_dialogs": False,
                        "request_id": req_id,
                    },
                }
            ],
        }
        print(f"Submitting TCIA Package 948 ({pkg_meta.get('total_files')} files) to {connect_url}")
        print(f"Free disk before: {free_gb:.2f} GB")

        r_start = requests.post(
            f"{connect_url}/v5/connect/transfers/start",
            json=payload,
            headers={"Content-Type": "application/json", "Origin": "https://faspex.cancerimagingarchive.net"},
            timeout=300,
        )
        print("Start response:", r_start.status_code, r_start.text[:400])
        r_start.raise_for_status()
        start_data = r_start.json()
        spec0 = start_data["transfer_specs"][0]
        transfer_uuid = spec0.get("uuid") or spec0["transfer_spec"].get("tags", {}).get("aspera", {}).get("xfer_id")

    t0 = time.time()
    pbar = tqdm(total=None, desc="[BraTS-Africa TCIA Download]", unit="B", unit_scale=True)
    last_bytes = 0
    final_info: dict[str, Any] = {}

    while True:
        r_act = requests.post(
            f"{connect_url}/v5/connect/transfers/activity",
            json={"aspera_connect_settings": {"app_id": app_id}},
            headers={"Content-Type": "application/json", "Origin": "https://faspex.cancerimagingarchive.net"},
            timeout=30,
        )
        r_act.raise_for_status()
        act = r_act.json()
        transfers = act.get("transfers", [])
        match = None
        for tr in transfers:
            tr_id = tr.get("uuid") or tr.get("transfer_spec", {}).get("tags", {}).get("aspera", {}).get("xfer_id")
            tr_req = tr.get("transfer_spec", {}).get("tags", {}).get("aspera", {}).get("aspera_connect_settings", {}).get("request_id")
            if tr_req == req_id or (transfer_uuid and tr_id == transfer_uuid) or tr.get("title") == "PKG - BraTS-Africa":
                match = tr
                break
        if match is None and transfers:
            match = transfers[-1]

        if match is not None:
            final_info = match
            status = str(match.get("status", "")).lower()
            bytes_exp = int(match.get("bytes_expected", 0) or 0)
            bytes_wr = int(match.get("bytes_written", 0) or 0)
            if bytes_exp > 0 and pbar.total != bytes_exp:
                pbar.total = bytes_exp
                pbar.refresh()
            if bytes_wr > last_bytes:
                pbar.update(bytes_wr - last_bytes)
                last_bytes = bytes_wr
            pbar.set_postfix(status=status, file=str(match.get("current_file", ""))[-28:], refresh=False)
            if status in ("completed", "finished"):
                break
            if status in ("failed", "cancelled", "canceled", "error"):
                pbar.close()
                raise RuntimeError(f"Aspera Connect transfer failed: {json.dumps(match)[:600]}")

        time.sleep(3.0)

    pbar.close()
    elapsed = time.time() - t0
    nifti_files = sorted(dest_dir.rglob("*.nii.gz"))
    print(f"Downloaded {len(nifti_files)} .nii.gz files in {elapsed:.1f}s. Computing SHA-256 checksums...")

    file_records = []
    total_bytes = 0
    for fp in tqdm(nifti_files, desc="[Step 0 SHA-256 Integrity]", unit="file"):
        sz = fp.stat().st_size
        total_bytes += sz
        file_records.append(
            {
                "relative_path": str(fp.relative_to(dest_dir)),
                "size_bytes": sz,
                "sha256": sha256_file(fp),
            }
        )

    xlsx_path = dest_dir / "BraTS-Africa_TCIA_datainfo_v2.xlsx"
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_collection": "https://www.cancerimagingarchive.net/collection/brats-africa/",
        "doi": "10.7937/v8h6-8x67",
        "license": "CC BY 4.0",
        "faspex_package_id": "948",
        "expected_files_faspex": int(pkg_meta.get("total_files", 0)),
        "observed_nifti_files": len(nifti_files),
        "total_nifti_bytes": total_bytes,
        "total_nifti_gib": round(total_bytes / (1024**3), 4),
        "download_elapsed_seconds": round(elapsed, 2),
        "disk_free_gb_after": round(shutil.disk_usage(dest_dir).free / (1024**3), 2),
        "datainfo_xlsx_sha256": sha256_file(xlsx_path) if xlsx_path.exists() else None,
        "aspera_transfer_summary": {
            "status": final_info.get("status"),
            "bytes_written": final_info.get("bytes_written"),
            "bytes_expected": final_info.get("bytes_expected"),
            "file_counts": final_info.get("file_counts"),
        },
        "files": file_records,
    }
    manifest_out = dest_dir / "step0_download_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved integrity manifest: {manifest_out} ({len(nifti_files)} NIfTIs, {manifest['total_nifti_gib']} GiB)")


if __name__ == "__main__":
    main()
