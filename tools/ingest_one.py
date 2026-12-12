#!/usr/bin/env python3
"""Ingest one San Antonio open data collection into the 210maps Portolan v0.3.0 catalog.

Supports:
  - arcgis_rest: paginated direct ArcGIS FeatureServer/Table queries -> native-CRS
    Hilbert-sorted GeoParquet + WGS84 PMTiles (or ZSTD Parquet for non-spatial tables)
  - ckan_s3 / ckan_s3_multi / ckan_datastore: httpx streaming downloads (avoiding
    urllib's :443 SigV4 bug) -> CSV/XLSX -> GeoParquet+PMTiles for coord-bearing tables
    or ZSTD Parquet with Bexar County bbox for tabular datasets.

Also outputs a DuckDB column profile JSON to <profiles-dir>/<collection_id>.json.
"""

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import duckdb
import geopandas as gpd
import geoparquet_io as gpio
import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
import shapely
from pmtiles.reader import MmapSource
from pmtiles.reader import Reader as PMTilesReader
from shapely.ops import transform as shapely_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stac_utils import (  # noqa: E402
    BEXAR_BBOX,
    COSA_GIS_TERMS_URL,
    SCHEMA_FILE,
    SCHEMA_PORTOLAN_V030,
    SCHEMA_PROJECTION,
    SCHEMA_TABLE,
    SCHEMA_WEB_MAP_LINKS,
    arrow_type_to_stac,
    browser_url_for,
    build_default_style,
    build_navigation_links,
    full_extent_zoom,
    pick_collection_color,
    profile_parquet,
    render_baseline_thumbnail,
    sha256_multihash,
    sync_catalog_links,
    utc_now_rfc3339,
    write_json_atomic,
)

WORK_DIR = Path(__file__).resolve().parent.parent / "work"
DEFAULT_PLAN = WORK_DIR / "catalog_plan.json"
DEFAULT_PROFILES = WORK_DIR / "profiles"
DEFAULT_CATALOG_ROOT = Path(__file__).resolve().parent.parent / "catalog"

# Generous bounding box around Bexar County + surrounding Texas counties to filter (0, 0) / corrupt coords
PLAUSIBLE_BEXAR_WGS84 = (-100.5, 28.0, -96.5, 31.0)


def http_get_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    max_attempts: int = 5,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                wait_s = min(2.0 ** attempt, 30.0)
                print(f"  retry {attempt}/{max_attempts} after error ({exc}); sleeping {wait_s:.0f}s", file=sys.stderr)
                time.sleep(wait_s)
    raise RuntimeError(f"GET {url} failed after {max_attempts} attempts: {last_exc}")


def download_file_streaming(client: httpx.Client, url: str, dest: Path, max_attempts: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with client.stream("GET", url) as resp:
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        f.write(chunk)
            return dest
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                wait_s = min(2.0 ** attempt, 20.0)
                print(f"  download retry {attempt}/{max_attempts} ({exc}); sleeping {wait_s:.0f}s", file=sys.stderr)
                time.sleep(wait_s)
    raise RuntimeError(f"Download {url} failed after {max_attempts} attempts: {last_exc}")


def fetch_arcgis_layer(
    layer_url: str,
    entry: dict[str, Any],
    work_dir: Path,
) -> tuple[gpd.GeoDataFrame | None, pd.DataFrame | None, dict[str, str], str | None]:
    """Fetch an ArcGIS Feature Layer or Table via direct paginated REST queries."""
    field_descriptions: dict[str, str] = {}
    with httpx.Client(timeout=90.0, follow_redirects=True) as client:
        meta = http_get_with_retry(client, layer_url, params={"f": "json"}).json()
        for fld in meta.get("fields") or []:
            fname = fld.get("name")
            alias = fld.get("alias")
            if fname and alias and alias != fname:
                field_descriptions[fname] = alias

        max_rec = int(meta.get("maxRecordCount") or entry.get("max_record_count") or 1000)
        page_size = min(max_rec, 2000)
        oid_field = meta.get("objectIdField") or (meta.get("uniqueIdField") or {}).get("name") or "OBJECTID"

        cnt_resp = http_get_with_retry(
            client,
            f"{layer_url}/query",
            params={"where": "1=1", "returnCountOnly": "true", "f": "json"},
        ).json()
        total = int(cnt_resp.get("count") or 0)
        print(f"  ArcGIS REST {layer_url}: count={total}, page_size={page_size}, oid={oid_field}")

        geom_type = meta.get("geometryType") or entry.get("geometry_type")
        sr = (meta.get("extent") or {}).get("spatialReference") or {}
        wkid = sr.get("latestWkid") or sr.get("wkid")
        native_crs = entry.get("native_crs") or (f"EPSG:{wkid}" if wkid else "EPSG:4326")

        if not geom_type:
            # Non-spatial ArcGIS Table
            rows: list[dict[str, Any]] = []
            offset = 0
            while True:
                data = http_get_with_retry(
                    client,
                    f"{layer_url}/query",
                    params={
                        "where": "1=1",
                        "outFields": "*",
                        "orderByFields": f"{oid_field} ASC",
                        "resultOffset": offset,
                        "resultRecordCount": page_size,
                        "f": "json",
                    },
                ).json()
                feats = data.get("features") or []
                if not feats:
                    break
                rows.extend(f.get("attributes") or {} for f in feats)
                offset += len(feats)
                if not data.get("exceededTransferLimit") and len(feats) < page_size:
                    break
            return None, pd.DataFrame(rows), field_descriptions, None

        # Spatial Feature Layer: paginate f=geojson in EPSG:4326, then reproject to native CRS
        chunks: list[gpd.GeoDataFrame] = []
        offset = 0
        page_num = 0
        while True:
            page_num += 1
            resp = http_get_with_retry(
                client,
                f"{layer_url}/query",
                params={
                    "where": "1=1",
                    "outFields": "*",
                    "outSR": "4326",
                    "orderByFields": f"{oid_field} ASC",
                    "resultOffset": offset,
                    "resultRecordCount": page_size,
                    "f": "geojson",
                },
            )
            page_file = work_dir / f"page_{page_num:05d}.geojson"
            page_file.write_bytes(resp.content)
            payload = json.loads(resp.content)
            feats = payload.get("features") or []
            if not feats:
                break
            gdf_page = gpd.read_file(page_file)
            chunks.append(gdf_page)
            page_file.unlink(missing_ok=True)
            offset += len(feats)
            if page_num % 25 == 0 or offset >= total:
                print(f"  fetched {offset}/{total} features...")
            exceeded = (payload.get("properties") or {}).get("exceededTransferLimit", False)
            if not exceeded and len(feats) < page_size:
                break

        if not chunks:
            raise RuntimeError(f"Zero features returned from {layer_url}")

        gdf = gpd.GeoDataFrame(pd.concat(chunks, ignore_index=True), geometry="geometry", crs="EPSG:4326")

        # Normalize upstream ArcGIS CRS bugs: some CoSA COVID layers mix EPSG:3857 meters
        # into CRS84 or store placeholder (0, 0) points for countywide time-series tables.
        t_3857_to_4326 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
        fixed_merc = 0
        new_geoms = []
        for geom in gdf.geometry:
            if geom is None or geom.is_empty:
                new_geoms.append(None)
                continue
            b = geom.bounds
            if abs(b[0]) > 180.0 or abs(b[2]) > 180.0 or abs(b[1]) > 90.0 or abs(b[3]) > 90.0:
                try:
                    geom = shapely_transform(t_3857_to_4326.transform, geom)
                    fixed_merc += 1
                except Exception:
                    geom = None
            new_geoms.append(geom)
        if fixed_merc:
            print(f"  reprojected {fixed_merc} raw EPSG:3857 geometries back to EPSG:4326")
            gdf = gdf.set_geometry(gpd.GeoSeries(new_geoms, index=gdf.index, crs="EPSG:4326"))

        minx, miny, maxx, maxy = PLAUSIBLE_BEXAR_WGS84
        bounds_df = gdf.geometry.bounds
        in_bexar = (
            gdf.geometry.notna()
            & ~gdf.geometry.is_empty
            & (bounds_df["minx"] >= minx)
            & (bounds_df["maxx"] <= maxx)
            & (bounds_df["miny"] >= miny)
            & (bounds_df["maxy"] <= maxy)
        )
        n_total = len(gdf)
        n_valid = int(in_bexar.sum())
        n_invalid = n_total - n_valid

        # Detect countywide time-series tables stuffed into Esri Point layers with (0,0) dummies:
        # emit as clean tabular Parquet so 100% of rows are preserved without bogus [0,0,0,0] bbox.
        distinct_valid_pts = 0
        if n_valid > 0:
            c_pts = gdf.loc[in_bexar, "geometry"].centroid
            distinct_valid_pts = len({(round(float(p.x), 3), round(float(p.y), 3)) for p in c_pts})

        if n_valid == 0 or (n_invalid > 0 and (n_invalid / max(n_total, 1)) > 0.25 and distinct_valid_pts <= 2):
            print(
                f"  converting dummy-geometry ArcGIS layer to tabular Parquet "
                f"(valid_bexar={n_valid}/{n_total}, distinct_pts={distinct_valid_pts})"
            )
            df_attrs = pd.DataFrame(gdf.drop(columns=["geometry"]))
            return None, df_attrs, field_descriptions, None

        if n_invalid > 0:
            print(f"  filtered {n_invalid} out-of-bounds/null geometries from ArcGIS layer")
            gdf = gdf.loc[in_bexar].copy()

        if native_crs and native_crs != "EPSG:4326":
            try:
                gdf = gdf.to_crs(native_crs)
            except Exception as exc:
                print(f"  warning: could not project to {native_crs} ({exc}); keeping EPSG:4326", file=sys.stderr)
                native_crs = "EPSG:4326"
        return gdf, None, field_descriptions, native_crs


def load_tabular_file(path: Path, source_label: str | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        try:
            df = pd.read_csv(path, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(path, low_memory=False, encoding="latin-1")
    # Drop completely empty unnamed columns sometimes produced by trailing CSV commas
    drop_cols = [c for c in df.columns if str(c).startswith("Unnamed:") and df[c].isna().all()]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    if source_label is not None:
        df["_source_resource"] = source_label
    return df


def fetch_ckan_sources(
    entry: dict[str, Any],
    work_dir: Path,
) -> tuple[gpd.GeoDataFrame | None, pd.DataFrame | None, str | None]:
    urls: list[str] = entry["urls"]
    res_names: list[str] = entry.get("resource_names") or [f"part_{i}" for i in range(len(urls))]
    downloaded: list[tuple[Path, str]] = []

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        for i, url in enumerate(urls):
            url_clean = url.split("?", 1)[0]
            ext = Path(url_clean).suffix.lower()
            if ext not in (".csv", ".xlsx", ".xls"):
                ext = ".csv"
            dest = work_dir / f"source_{i:02d}{ext}"
            print(f"  downloading {url} -> {dest.name}")
            download_file_streaming(client, url, dest)
            downloaded.append((dest, res_names[i] if i < len(res_names) else dest.name))

    coord_cfg = entry.get("coord_columns")
    if not coord_cfg:
        # Pure tabular: stream via DuckDB for CSVs (handles 6.5M-row SAPD CSV effortlessly!)
        all_csv = all(p.suffix.lower() == ".csv" for p, _ in downloaded)
        if all_csv and len(downloaded) == 1:
            return None, None, str(downloaded[0][0])
        frames = [
            load_tabular_file(p, lbl if len(downloaded) > 1 else None)
            for p, lbl in downloaded
        ]
        df = pd.concat(frames, ignore_index=True)
        return None, df, None

    # Coord-bearing CKAN table -> GeoDataFrame with per-row EPSG:4326 vs EPSG:2278 detection
    frames = [
        load_tabular_file(p, lbl if len(downloaded) > 1 else None)
        for p, lbl in downloaded
    ]
    df = pd.concat(frames, ignore_index=True)
    x_col = coord_cfg["x"]
    y_col = coord_cfg["y"]
    xs = pd.to_numeric(df[x_col], errors="coerce")
    ys = pd.to_numeric(df[y_col], errors="coerce")

    # Fill missing primary coords from optional fallback lon/lat columns (e.g., preliminary-plan-reviews)
    fb_lon_col = coord_cfg.get("fallback_lon")
    fb_lat_col = coord_cfg.get("fallback_lat")
    if fb_lon_col and fb_lat_col and fb_lon_col in df.columns and fb_lat_col in df.columns:
        fb_x = pd.to_numeric(df[fb_lon_col], errors="coerce")
        fb_y = pd.to_numeric(df[fb_lat_col], errors="coerce")
        need_fb = xs.isna() | ys.isna() | (xs == 0) | (ys == 0)
        xs = xs.where(~need_fb, fb_x)
        ys = ys.where(~need_fb, fb_y)

    is_wgs = (xs >= -101.0) & (xs <= -96.0) & (ys >= 28.0) & (ys <= 31.0)
    is_2278 = (xs >= 1_900_000.0) & (xs <= 2_400_000.0) & (ys >= 13_400_000.0) & (ys <= 14_000_000.0)
    n_wgs = int(is_wgs.sum())
    n_2278 = int(is_2278.sum())
    valid_mask = is_wgs | is_2278
    n_dropped = int((~valid_mask).sum())
    print(f"  per-row CRS detection: epsg2278={n_2278}, epsg4326={n_wgs}, invalid_or_null={n_dropped}")

    if n_wgs == 0 and n_2278 == 0:
        print("  no valid coordinates found; falling back to tabular Parquet")
        return None, df, None

    df_valid = df.loc[valid_mask].copy()
    xv = xs.loc[valid_mask].to_numpy(dtype=float)
    yv = ys.loc[valid_mask].to_numpy(dtype=float)
    wgs_sub = is_wgs.loc[valid_mask].to_numpy()

    if n_2278 == 0:
        # 100% WGS84 (e.g., building-permit-applications, preliminary-plan-reviews, smart-streetlights)
        crs_str = "EPSG:4326"
        geoms = gpd.points_from_xy(xv, yv)
    elif n_wgs == 0:
        crs_str = "EPSG:2278"
        geoms = gpd.points_from_xy(xv, yv)
    else:
        # Mixed EPSG:2278 + EPSG:4326 in the same CSV: project WGS84 rows into native EPSG:2278
        crs_str = "EPSG:2278"
        t_4326_to_2278 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:2278", always_xy=True)
        tx, ty = t_4326_to_2278.transform(xv[wgs_sub], yv[wgs_sub])
        xv_out = xv.copy()
        yv_out = yv.copy()
        xv_out[wgs_sub] = np.asarray(tx, dtype=float)
        yv_out[wgs_sub] = np.asarray(ty, dtype=float)
        geoms = gpd.points_from_xy(xv_out, yv_out)
        print(f"  normalized {n_wgs} EPSG:4326 rows into EPSG:2278 (total valid={len(df_valid)})")

    gdf = gpd.GeoDataFrame(df_valid, geometry=geoms, crs=crs_str)

    # Final Bexar-region sanity filter
    gdf_wgs = gdf.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = PLAUSIBLE_BEXAR_WGS84
    in_bounds = (
        (gdf_wgs.geometry.x >= minx)
        & (gdf_wgs.geometry.x <= maxx)
        & (gdf_wgs.geometry.y >= miny)
        & (gdf_wgs.geometry.y <= maxy)
    )
    dropped_oob = int((~in_bounds).sum())
    if dropped_oob:
        print(f"  filtered {dropped_oob} out-of-bounds coordinate rows")
        gdf = gdf.loc[in_bounds].copy()

    # Drop redundant lat/lon columns per Portolan best practice when geometry encodes them
    redundant = [c for c in ("LAT", "LONG", "Lat", "Long", "lat", "lon", "latitude", "longitude") if c in gdf.columns]
    if redundant and crs_str == "EPSG:4326":
        gdf = gdf.drop(columns=redundant)

    return gdf, None, crs_str


def write_portolan_geoparquet(
    gdf: gpd.GeoDataFrame,
    out_parquet: Path,
    work_dir: Path,
) -> tuple[gpd.GeoDataFrame, list[float], int]:
    """Repair geometries, write Hilbert-sorted GeoParquet 1.1 with bbox covering & ZSTD."""
    initial_n = len(gdf)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = shapely.make_valid(gdf.geometry.to_numpy())
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    dropped = initial_n - len(gdf)

    # Drop any pre-existing 'bbox' column to avoid clash with covering column
    if "bbox" in gdf.columns:
        gdf = gdf.drop(columns=["bbox"])

    tmp_raw = work_dir / "raw_geo.parquet"
    gdf.to_parquet(tmp_raw, index=False, compression="zstd")

    tbl = gpio.read(str(tmp_raw))
    tbl = tbl.add_bbox()
    if tbl.num_rows > 1:
        tbl = tbl.sort_hilbert()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tbl.write(
        str(out_parquet),
        compression="ZSTD",
        row_group_rows=100_000,
        geoparquet_version="1.1",
        overwrite=True,
    )

    gdf_wgs84 = gdf.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = [round(float(v), 6) for v in gdf_wgs84.total_bounds]
    bbox_wgs84 = [minx, miny, maxx, maxy]
    return gdf_wgs84, bbox_wgs84, dropped


def write_portolan_tabular_parquet(
    df: pd.DataFrame | None,
    single_csv_path: str | None,
    out_parquet: Path,
) -> None:
    """Write ZSTD Parquet with <=100,000 rows per row group."""
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if single_csv_path is not None:
        con = duckdb.connect()
        p_in = single_csv_path.replace("'", "''")
        p_out = str(out_parquet).replace("'", "''")
        try:
            con.execute(
                f"""
                COPY (SELECT * FROM read_csv_auto('{p_in}', sample_size=-1, quote='"'))
                TO '{p_out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000);
                """
            )
            con.close()
            return
        except Exception as exc:
            con.close()
            print(f"  DuckDB CSV load fallback to pandas ({exc})", file=sys.stderr)
            df = load_tabular_file(Path(single_csv_path))

    assert df is not None
    # Convert mixed-object columns safely to strings so PyArrow never chokes
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].where(df[col].notna(), None).map(
                lambda v: None if v is None else str(v)
            )
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out_parquet, compression="zstd", row_group_size=100_000)


def generate_pmtiles(
    gdf_wgs84: gpd.GeoDataFrame,
    bbox_wgs84: list[float],
    coll_id: str,
    geom_type: str,
    out_pmtiles: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Generate PMTiles via tippecanoe with safe minzoom/maxzoom so initial view is never blank."""
    geojsonseq = work_dir / f"{coll_id}.geojsonseq"
    # Serialize WGS84 features cleanly to GeoJSONSeq
    gdf_export = gdf_wgs84.copy()
    for col in gdf_export.columns:
        if col == "geometry":
            continue
        if pd.api.types.is_datetime64_any_dtype(gdf_export[col]):
            gdf_export[col] = gdf_export[col].astype(str)
    gdf_export.to_file(geojsonseq, driver="GeoJSONSeq")

    ext_z = full_extent_zoom(bbox_wgs84)
    min_z = max(0, min(ext_z - 1, 9))
    n_feats = len(gdf_export)
    if n_feats <= 500:
        max_z = 14
    elif n_feats <= 20_000:
        max_z = 14
    else:
        max_z = 15

    cmd = [
        "tippecanoe",
        "-o",
        str(out_pmtiles),
        "-l",
        coll_id,
        "-Z",
        str(min_z),
        "-z",
        str(max_z),
        "--read-parallel",
        "--force",
        "--quiet",
    ]
    if n_feats <= 5_000:
        cmd.extend(["--no-feature-limit", "--no-tile-size-limit", "--no-tiny-polygon-reduction"])
    else:
        cmd.extend(["--drop-densest-as-needed", "--extend-zooms-if-still-dropping"])
    cmd.append(str(geojsonseq))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tippecanoe failed ({proc.returncode}): {proc.stderr}")

    with out_pmtiles.open("rb") as f:
        reader = PMTilesReader(MmapSource(f))
        hdr = reader.header()
        meta = reader.metadata()
    layers = [lyr["id"] for lyr in (meta.get("vector_layers") or [])] or [coll_id]
    return {
        "min_zoom": hdr.get("min_zoom"),
        "max_zoom": hdr.get("max_zoom"),
        "layers": layers,
    }


def sanitize_description(raw: str) -> str:
    """Strip HTML tags, remove hijacked spam domains, and avoid bare URLs."""
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove known hijacked CoSA metadata domain (sabexarcountmein.org)
    text = re.sub(r"https?://(?:www\.)?sabexarcountmein\.org\S*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bsabexarcountmein\.org\b", "", text, flags=re.IGNORECASE)
    text = " ".join(text.split())
    # Wrap any remaining bare URLs in markdown links so browser renders them clickable
    text = re.sub(
        r"(?<![(\[<\"'])(https?://[^\s)\]>\"',;]+)",
        lambda m: f"[{m.group(1)}]({m.group(1)})",
        text,
    )
    return text.strip()


def write_collection_docs_and_stac(
    entry: dict[str, Any],
    plan: dict[str, Any],
    coll_dir: Path,
    parquet_path: Path,
    profile: dict[str, Any],
    field_descriptions: dict[str, str],
    pmtiles_path: Path | None,
    pmtiles_info: dict[str, Any] | None,
    style_path: Path | None,
    thumb_path: Path | None,
) -> None:
    target_cfg = plan["target"]
    subcat = entry["subcatalog"]
    coll_id = entry["collection_id"]
    title = entry["title"]
    is_spatial = profile["is_spatial"]
    crs_str = profile["crs"]
    bbox = profile["bbox_wgs84"]
    updated = utc_now_rfc3339()
    public_base = target_cfg["public_base"].rstrip("/")
    rel_json_path = f"{subcat}/{coll_id}/collection.json"
    parquet_url = f"{public_base}/{subcat}/{coll_id}/{parquet_path.name}"

    # Build table:columns
    table_columns: list[dict[str, str]] = []
    for col in profile["columns"]:
        cname = col["name"]
        if cname == "bbox":
            desc = "GeoParquet 1.1 per-feature bounding box struct (xmin, ymin, xmax, ymax) for row-group pruning."
        elif cname == "geometry":
            desc = f"Feature geometry ({entry.get('geometry_type') or 'Vector'}) stored in {crs_str or 'EPSG:4326'}."
        else:
            alias = field_descriptions.get(cname)
            if alias:
                desc = f"{alias} (source field `{cname}`)."
            else:
                desc = f"Source attribute `{cname}` ({col['dtype']}; publisher has not released a separate field definition)."
        table_columns.append({
            "name": cname,
            "type": arrow_type_to_stac(col["dtype"]),
            "description": desc,
        })

    # License
    license_id = entry.get("license") or "other"
    if license_id not in ("CC-BY-4.0", "CC0-1.0", "other"):
        license_id = "other"

    # Extensions
    extensions = [SCHEMA_PORTOLAN_V030, SCHEMA_TABLE, SCHEMA_FILE]
    if is_spatial:
        extensions.append(SCHEMA_WEB_MAP_LINKS)
        if crs_str and crs_str.startswith("EPSG:"):
            extensions.append(SCHEMA_PROJECTION)

    # Assets
    assets: dict[str, dict[str, Any]] = {
        "data": {
            "href": f"./{parquet_path.name}",
            "type": "application/vnd.apache.parquet",
            "title": f"{title} ({'GeoParquet' if is_spatial else 'Parquet'})",
            "description": (
                f"Primary {'Hilbert-sorted GeoParquet 1.1 dataset with bbox covering column in ' + (crs_str or 'EPSG:4326') if is_spatial else 'ZSTD-compressed Parquet table'} for {title}."
            ),
            "roles": ["data"],
            "file:size": parquet_path.stat().st_size,
            "file:checksum": sha256_multihash(parquet_path),
        }
    }
    if is_spatial and pmtiles_path and pmtiles_path.exists():
        assets["visual"] = {
            "href": f"./{pmtiles_path.name}",
            "type": "application/vnd.pmtiles",
            "title": f"{title} Vector Tiles (PMTiles)",
            "description": f"Web Mercator vector tile archive (PMTiles) for interactive browser rendering of {title}.",
            "roles": ["visual"],
            "file:size": pmtiles_path.stat().st_size,
            "file:checksum": sha256_multihash(pmtiles_path),
        }
    if is_spatial and style_path and style_path.exists():
        assets["style-default"] = {
            "href": f"./styles/{style_path.name}",
            "type": "application/vnd.mapbox.style+json",
            "title": "Default Style",
            "description": f"Default MapLibre GL v8 vector tile style for {title}.",
            "roles": ["style", "default"],
            "file:size": style_path.stat().st_size,
            "file:checksum": sha256_multihash(style_path),
        }
    if is_spatial and thumb_path and thumb_path.exists():
        assets["thumbnail"] = {
            "href": f"./{thumb_path.name}",
            "type": "image/jpeg",
            "title": f"{title} Preview",
            "description": f"3:2 map preview thumbnail rendered from the default style for {title}.",
            "roles": ["thumbnail"],
            "file:size": thumb_path.stat().st_size,
            "file:checksum": sha256_multihash(thumb_path),
        }

    # Links
    source_page = entry.get("source_page_url") or "https://data.sanantonio.gov"
    links: list[dict[str, Any]] = [
        {"rel": "root", "href": "../../catalog.json", "type": "application/json"},
        {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
        {
            "rel": "describedby",
            "href": "./README.md",
            "type": "text/markdown",
            "title": f"{title} README",
        },
        {
            "rel": "agents",
            "href": "./AGENTS.md",
            "type": "text/markdown",
            "title": f"{title} agent guide",
        },
        {
            "rel": "via",
            "href": source_page,
            "type": "text/html",
            "title": "Upstream City of San Antonio source page",
        },
    ]
    if license_id == "other":
        links.append({
            "rel": "license",
            "href": COSA_GIS_TERMS_URL,
            "type": "text/html",
            "title": "City of San Antonio Open Data / GIS Terms of Use",
        })
    if is_spatial and pmtiles_path and pmtiles_info:
        links.append({
            "rel": "pmtiles",
            "href": f"./{pmtiles_path.name}",
            "type": "application/vnd.pmtiles",
            "title": f"{title} PMTiles",
            "pmtiles:layers": pmtiles_info["layers"],
        })
    links.extend(build_navigation_links(rel_json_path, target_cfg))

    raw_desc = sanitize_description(entry.get("description") or "")
    base_summary = raw_desc if raw_desc else f"{title} published by {entry.get('organization') or 'City of San Antonio'}."
    stac_desc = (
        f"{base_summary} Mirrored from [City of San Antonio Open Data]({source_page}) in cloud-native "
        f"{'GeoParquet and PMTiles' if is_spatial else 'ZSTD Parquet'} format. "
        f"Explore and download on the [210maps data browser]({browser_url_for(rel_json_path, target_cfg)}), "
        f"and read [AGENTS.md](AGENTS.md) for DuckDB queries and schema details."
    )

    collection: dict[str, Any] = {
        "type": "Collection",
        "stac_version": "1.1.0",
        "stac_extensions": extensions,
        "id": coll_id,
        "title": title,
        "description": stac_desc,
        "license": license_id,
        "keywords": sorted({*(entry.get("tags") or []), "San Antonio", "Bexar County", subcat}),
        "providers": [
            {
                "name": entry.get("organization") or "City of San Antonio",
                "roles": ["producer"],
                "url": source_page,
            },
            {
                "name": "Isaac Corley",
                "roles": ["host"],
                "url": "https://isaac.earth",
            },
        ],
        "extent": {
            "spatial": {"bbox": [bbox]},
            "temporal": {"interval": [profile.get("temporal_interval") or [None, None]]},
        },
        "updated": updated,
        "table:columns": table_columns,
        "table:row_count": profile["row_count"],
        "assets": assets,
        "links": links,
    }
    if is_spatial:
        collection["geoparquet:feature_count"] = profile["row_count"]
        if crs_str and crs_str.startswith("EPSG:"):
            try:
                collection["proj:code"] = crs_str
            except Exception:
                pass

    write_json_atomic(coll_dir / "collection.json", collection)

    # Write collection README.md
    schema_lines = ["| Column | Type | Null % | Description |", "| --- | --- | ---: | --- |"]
    desc_by_name = {c["name"]: c["description"] for c in table_columns}
    for col in profile["columns"]:
        schema_lines.append(
            f"| `{col['name']}` | `{col['dtype']}` | {col['null_pct']}% | {desc_by_name[col['name']]} |"
        )

    sql_load = "INSTALL spatial; LOAD spatial;\nINSTALL httpfs; LOAD httpfs;\n\n" if is_spatial else "INSTALL httpfs; LOAD httpfs;\n\n"
    readme_text = (
        f"# {title}\n\n"
        f"**[Open in data browser]({browser_url_for(rel_json_path, target_cfg)}) · "
        f"[Hosting repository]({target_cfg['hosting_url']})**\n\n"
        f"> **For agents:** Read [AGENTS.md](AGENTS.md) for CRS notes, join keys, and runnable DuckDB recipes.\n\n"
        f"{base_summary}\n\n"
        f"## Quick Start (DuckDB)\n\n"
        f"```sql\n"
        f"{sql_load}"
        f"SELECT count(*) AS row_count\n"
        f"FROM read_parquet('{parquet_url}');\n"
        f"```\n\n"
        f"## Schema\n\n"
        + "\n".join(schema_lines)
        + "\n\n"
        f"## License & Provenance\n\n"
        f"- **Producer:** {entry.get('organization') or 'City of San Antonio'}\n"
        f"- **Upstream source:** [{source_page}]({source_page})\n"
        f"- **License:** `{license_id}`"
        + (f" ([City of San Antonio Open Data / GIS Terms]({COSA_GIS_TERMS_URL}))" if license_id == "other" else "")
        + "\n"
        f"- **Native CRS:** `{crs_str or 'Non-spatial tabular (Bexar County AOI bbox)'}`\n"
        f"- **Mirror sync timestamp:** See `updated` in `collection.json`.\n"
    )
    (coll_dir / "README.md").write_text(readme_text)

    # Write collection AGENTS.md (substantive, non-stub guide)
    crs_note = (
        f"Native CRS is `{crs_str}`. "
        + (
            "Units are **US survey feet** (`ST_Area` returns sq ft; divide by `27878400.0` for sq mi or `43560.0` for acres)."
            if crs_str in ("EPSG:2278", "EPSG:6588")
            else "Units are decimal degrees (reproject to `EPSG:2278` or `EPSG:32614` before computing areas or distances)."
            if crs_str == "EPSG:4326"
            else "Check CRS units before distance/area calculations."
        )
        if is_spatial
        else "Non-spatial Parquet table (no geometry column). `extent.spatial.bbox` covers Bexar County as an informational area of interest."
    )
    join_cols = entry.get("geo_join_columns") or []
    join_note = (
        f"Potential geographic join columns: {', '.join(f'`{c}`' for c in join_cols)}."
        if join_cols
        else "Inspect `table:columns` in `collection.json` for join keys with sibling collections."
    )
    sample_cols = [c["name"] for c in profile["columns"] if c["name"] not in ("geometry", "bbox")][:5]
    select_list = ", ".join(f'"{c}"' for c in sample_cols) or "*"
    agents_text = (
        f"# AGENTS.md — {title}\n\n"
        f"## Access\n\n"
        f"- **Data URL:** `{parquet_url}`\n"
        f"- **STAC Collection:** `{public_base}/{rel_json_path}`\n"
        f"- **Upstream Source:** {source_page}\n\n"
        f"## Coordinate System & Geography\n\n"
        f"{crs_note}\n\n"
        f"{join_note}\n\n"
        f"## Tested DuckDB Recipes\n\n"
        f"```sql\n"
        f"{sql_load}"
        f"-- Inspect sample records\n"
        f"SELECT {select_list}\n"
        f"FROM read_parquet('{parquet_url}')\n"
        f"LIMIT 10;\n"
        f"```\n\n"
        f"## Production Command\n\n"
        f"```bash\n"
        f"uv run --python 3.13 tools/ingest_one.py --collection {coll_id}\n"
        f"```\n"
    )
    (coll_dir / "AGENTS.md").write_text(agents_text)


def ingest_collection(
    plan_path: Path,
    collection_id: str,
    catalog_root: Path,
    profiles_dir: Path,
    skip_sync: bool = False,
) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text())
    entry = next((c for c in plan["collections"] if c["collection_id"] == collection_id), None)
    if entry is None:
        raise SystemExit(f"Collection '{collection_id}' not found in {plan_path}")

    subcat = entry["subcatalog"]
    coll_dir = catalog_root / subcat / collection_id
    coll_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = coll_dir / f"{collection_id}.parquet"
    pmtiles_path: Path | None = None
    pmtiles_info: dict[str, Any] | None = None
    style_path: Path | None = None
    thumb_path: Path | None = None
    field_descriptions: dict[str, str] = {}
    dropped_geoms = 0

    print(f"=== Ingesting {subcat}/{collection_id} ({entry['source_type']}) ===")
    with tempfile.TemporaryDirectory(prefix=f"210maps_{collection_id}_") as tmp_str:
        work_dir = Path(tmp_str)
        src_type = entry["source_type"]

        if src_type == "arcgis_rest":
            gdf, df, field_descriptions, crs_str = fetch_arcgis_layer(entry["urls"][0], entry, work_dir)
            single_csv = None
        elif src_type in ("ckan_s3", "ckan_s3_multi", "ckan_datastore"):
            gdf, df, single_csv_or_crs = fetch_ckan_sources(entry, work_dir)
            if gdf is not None:
                crs_str = single_csv_or_crs
                single_csv = None
            else:
                crs_str = None
                single_csv = single_csv_or_crs
        else:
            raise ValueError(f"Unsupported source_type: {src_type}")

        if gdf is not None:
            is_spatial = True
            gdf_wgs84, bbox_wgs84, dropped_geoms = write_portolan_geoparquet(gdf, parquet_path, work_dir)
            pmtiles_path = coll_dir / f"{collection_id}.pmtiles"
            geom_type = entry.get("geometry_type") or str(gdf_wgs84.geometry.geom_type.mode().iloc[0])
            pmtiles_info = generate_pmtiles(
                gdf_wgs84, bbox_wgs84, collection_id, geom_type, pmtiles_path, work_dir
            )
            style_dir = coll_dir / "styles"
            style_dir.mkdir(parents=True, exist_ok=True)
            style_path = style_dir / "default.json"
            style_doc = build_default_style(
                collection_id, entry["title"], subcat, geom_type, pmtiles_info["layers"][0]
            )
            write_json_atomic(style_path, style_doc)

            thumb_path = coll_dir / f"{collection_id}.thumb.jpg"
            fill_c, stroke_c = pick_collection_color(subcat, collection_id)
            render_baseline_thumbnail(gdf_wgs84, thumb_path, fill_c, stroke_c)
        else:
            is_spatial = False
            bbox_wgs84 = list(BEXAR_BBOX)
            write_portolan_tabular_parquet(df, single_csv, parquet_path)
            # Clean up any stale spatial artifacts if a previously spatial layer became tabular
            (coll_dir / f"{collection_id}.pmtiles").unlink(missing_ok=True)
            (coll_dir / f"{collection_id}.thumb.jpg").unlink(missing_ok=True)
            styles_dir = coll_dir / "styles"
            if styles_dir.is_dir():
                shutil.rmtree(styles_dir)

    profile_path = profiles_dir / f"{collection_id}.json"
    profile = profile_parquet(
        parquet_path=parquet_path,
        collection_id=collection_id,
        subcatalog=subcat,
        is_spatial=is_spatial,
        bbox_wgs84=bbox_wgs84,
        crs_str=crs_str,
        out_profile_path=profile_path,
        dropped_null_geoms=dropped_geoms,
    )

    write_collection_docs_and_stac(
        entry=entry,
        plan=plan,
        coll_dir=coll_dir,
        parquet_path=parquet_path,
        profile=profile,
        field_descriptions=field_descriptions,
        pmtiles_path=pmtiles_path,
        pmtiles_info=pmtiles_info,
        style_path=style_path,
        thumb_path=thumb_path,
    )

    if not skip_sync:
        sync_catalog_links(catalog_root, plan)

    print(
        f"  DONE {subcat}/{collection_id}: rows={profile['row_count']}, "
        f"parquet={profile['file_size_bytes']:,}B, spatial={is_spatial}, "
        f"profile={profile_path}"
    )
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a single collection into 210maps-catalog.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--collection", required=True, help="collection_id from catalog_plan.json")
    parser.add_argument("--catalog-root", type=Path, default=DEFAULT_CATALOG_ROOT)
    parser.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip updating parent/root catalog.json links (useful during parallel batch runs).",
    )
    args = parser.parse_args()
    ingest_collection(
        plan_path=args.plan,
        collection_id=args.collection,
        catalog_root=args.catalog_root,
        profiles_dir=args.profiles_dir,
        skip_sync=args.skip_sync,
    )


if __name__ == "__main__":
    main()
