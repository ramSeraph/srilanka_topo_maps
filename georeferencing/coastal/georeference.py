"""Georeference Nilaveli (sheet 16) and Kudremalai (sheet 17) from their printed graticules.

Example: python georeference.py 16 16-nilaveli.png output
The input PNG is the full source scan from the 63k-orig release.
The adjacent measured JSON files record the inner frame and minute bands.
"""

from pathlib import Path
import json
import subprocess
import numpy as np
import cv2
import rasterio as rio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from pyproj import Transformer

work = Path(__file__).resolve().parent
edges = [(0, 1), (1, 2), (3, 2), (0, 3)]
geo = Transformer.from_crs(5234, 4244, always_xy=True)
mer = Transformer.from_crs(5234, 3857, always_xy=True)
nat = Transformer.from_crs(3857, 5234, always_xy=True)
wgs = Transformer.from_crs(5234, 4326, always_xy=True)
cv2.setNumThreads(2)
names = {16: "16-nilaveli", 17: "17-kudremalai"}
coastal_longitude_arcsec = {16: -7.35, 17: 0.0}
from_geographic = Transformer.from_crs(4244, 5234, always_xy=True)


def source_datum_metadata(sid):
    return {
        "source_datum": "Historic Ceylon triangulation" if sid == 16 else "Kandawala",
        "source_datum_status": "assumed",
        "historical_longitude_correction_arcsec": coastal_longitude_arcsec[sid],
        "latitude_correction_arcsec": 0.0,
        "northing_offset_from_printed_graticule_m": 0.0,
    }


def place_coastal_frame(sid, corners):
    seconds = coastal_longitude_arcsec[sid]
    if seconds == 0:
        return corners.copy()
    longitude, latitude = geo.transform(*corners.T)
    return np.column_stack(
        from_geographic.transform(longitude + seconds / 3600, latitude)
    )


def fit_quad(q, obs):
    def errors(c):
        arr = []
        for e, s, m in obs:
            i, j = edges[e]
            lon, lat = geo.transform(*(c[i] * (1 - s) + c[j] * s))
            arr.append(
                (lon - m / 60) * 111320 * np.cos(np.deg2rad(lat))
                if e % 2 == 0
                else (lat - m / 60) * 110574
            )
        return np.array(arr)

    c = q.copy()
    for _ in range(5):
        er = errors(c)
        J = np.stack([errors(c + dv.reshape(4, 2)) - er for dv in np.eye(8)], axis=1)
        wt = np.minimum(1, 35 / np.maximum(1, abs(er)))
        c += np.linalg.lstsq(J * wt[:, None], -er * wt, rcond=None)[0].reshape(4, 2)
    return c


def model(d, obs):
    sid = d["sheet"]
    q = np.array(d["neighbor_quad"])
    c = fit_quad(q, obs)
    q = place_coastal_frame(sid, c)
    offset = np.median(q - c, axis=0)
    printed = c
    samples = 2001
    knots = []
    for e, (i, j) in enumerate(edges):
        t = np.linspace(0, 1, samples)
        p = printed[i] + (printed[j] - printed[i]) * t[:, None]
        values = geo.transform(*p.T)[e % 2] * 60
        knots_e = []
        for a, s, m in obs:
            if a != e:
                continue
            tt = (
                np.interp(m, values, t)
                if values[0] < values[-1]
                else np.interp(m, values[::-1], t[::-1])
            )
            if 0.0001 < tt < 0.9999:
                knots_e.append([tt, s, m])
        kn = np.array(sorted([[0.0, 0.0, -1], *knots_e, [1.0, 1.0, -1]]))
        assert np.all(np.diff(kn[:, :2], axis=0) > 0)
        knots.append(kn)
    return q, c, offset, knots


def curves(d, knots):
    result = []
    corners = np.array(d["corners"])
    for (i, j), edge, kn in zip(edges, d["edges"], knots):
        p, u, n = map(np.array, [edge["start"], edge["unit"], edge["normal"]])
        rail = np.array(edge["rail"])
        length = edge["length"]

        def raw(t, p=p, u=u, n=n, kn=kn, rail=rail, length=length):
            distance = np.interp(t, kn[:, 0], kn[:, 1]) * length
            return (
                p
                + u * distance[..., None]
                + n * np.interp(distance, rail[:, 0], rail[:, 1])[..., None]
            )

        a = corners[i] - raw(0.0)
        b = corners[j] - raw(1.0)

        def fn(t, a=a, b=b, raw=raw):
            return raw(t) + (1 - t)[..., None] * a + t[..., None] * b

        result.append(fn)
    return result


def prep(sid, out):
    d = json.loads((work / f"{sid}-measured.json").read_text())
    obs = [
        (e, c["frac"], c["minute"])
        for e, v in enumerate(d["edges"])
        for c in v["controls"]
        if not (sid == 17 and e == 3 and c["minute"] % 60 == 25)
    ]
    q, c, offset, knots = model(d, obs)
    residuals = []
    for fold in range(5):
        train = [o for o in obs if o[2] % 5 != fold]
        _, reference, _, kn = model(d, train)
        for e, s, m in obs:
            if m % 5 != fold:
                continue
            i, j = edges[e]
            tt = np.interp(s, kn[e][:, 1], kn[e][:, 0])
            lon, lat = geo.transform(*(reference[i] * (1 - tt) + reference[j] * tt))
            er = (
                (lon - m / 60) * 111320 * np.cos(np.deg2rad(lat))
                if e % 2 == 0
                else (lat - m / 60) * 110574
            )
            residuals.append([e, m, round(float(er), 2)])
    err = np.array(residuals)[:, 2]
    stat = dict(
        sheet=sid,
        source=d["file"],
        source_inner_corners_px=d["corners"],
        **source_datum_metadata(sid),
        working_geographic_crs="EPSG:4244",
        native_grid="EPSG:5234",
        output_crs="EPSG:3857",
        independent_grid_corners=c.tolist(),
        registered_grid_corners=q.tolist(),
        median_frame_translation_east_north_m=offset.tolist(),
        edge_order=["top", "right", "bottom", "left"],
        edge_controls=[k[1:-1].tolist() for k in knots],
        axis_cross_validation_rms_m=float(np.sqrt(np.mean(err**2))),
        axis_cross_validation_p90_m=float(np.percentile(abs(err), 90)),
        axis_cross_validation_max_m=float(max(abs(err))),
        cross_validation_edge_minute_error_m=residuals,
    )
    ring = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        xy = q[i] + (q[j] - q[i]) * np.arange(64)[:, None] / 64
        ring.extend(np.stack(wgs.transform(*xy.T), axis=-1).tolist())
    ring.append(ring[0])
    (out / (names[sid] + "-fit.json")).write_text(json.dumps(stat, indent=2))
    (out / (names[sid] + "-footprint.geojson")).write_text(
        json.dumps(
            dict(
                type="Feature",
                properties=dict(sheet=sid),
                geometry=dict(type="Polygon", coordinates=[ring]),
            )
        )
    )
    print(
        sid,
        "controls",
        [len(k) - 2 for k in knots],
        "shift",
        offset,
        "CV RMS/p90/max",
        stat["axis_cross_validation_rms_m"],
        stat["axis_cross_validation_p90_m"],
        stat["axis_cross_validation_max_m"],
        flush=True,
    )
    return d, q, curves(d, knots)


def warp(sid, source_path, out):
    d, q, f = prep(sid, out)
    c = np.array(d["corners"])
    points = np.concatenate(
        [q[i] + (q[j] - q[i]) * np.linspace(0, 1, 81)[:, None] for i, j in edges]
    )
    mx, my = mer.transform(*points.T)
    west = np.floor(min(mx) / 5) * 5
    north = np.ceil(max(my) / 5) * 5
    width = round(np.ceil(max(mx) / 5) - west / 5)
    height = round(north / 5 - np.floor(min(my) / 5))
    b = q[1] - q[0]
    g = q[3] - q[0]
    dist = q[2] + q[0] - q[3] - q[1]
    inv = np.linalg.inv(np.stack([b, g], axis=1))
    src = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    assert src is not None
    tmp = out / (names[sid] + "-native-warp.tif")
    final = out / (names[sid] + "-3857.tif")
    profile = dict(
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(west, north, 5, 5),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        photometric="RGB",
        compress="LZW",
        predictor=2,
    )
    with rio.Env(GDAL_CACHEMAX=64000000), rio.open(tmp, "w", **profile) as dst:
        dst.colorinterp = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
            ColorInterp.alpha,
        )
        dst.update_tags(
            SHEET=str(sid),
            SOURCE_FILE=d["file"],
            REPRODUCTION_YEAR="1942",
            WORKING_GEOGRAPHIC_CRS="EPSG:4244",
            **{
                key.upper(): str(value)
                for key, value in source_datum_metadata(sid).items()
            },
        )
        for _, win in dst.block_windows(1):
            w, h = win.width, win.height
            gy, gx = np.mgrid[0 : (h + 7) // 8 + 1, 0 : (w + 7) // 8 + 1]
            E, N = nat.transform(
                west + 5 * (win.col_off + gx * 8 + 0.5),
                north - 5 * (win.row_off + gy * 8 + 0.5),
            )
            p = np.stack([E, N], axis=-1) - q[0]
            uv = p @ inv.T
            for _ in range(4):
                uv = (p - uv[..., 0:1] * uv[..., 1:2] * dist) @ inv.T
            u, v = uv[..., 0], uv[..., 1]
            U = u[..., None]
            V = v[..., None]
            bilinear = (1 - V) * ((1 - U) * c[0] + U * c[1]) + V * (
                (1 - U) * c[3] + U * c[2]
            )
            xy = (
                (1 - V) * f[0](u)
                + V * f[2](u)
                + (1 - U) * f[3](v)
                + U * f[1](v)
                - bilinear
            )
            yy, xx = np.mgrid[:h, :w].astype("f") / 8
            sx = cv2.remap(xy.astype("f"), xx, yy, cv2.INTER_LINEAR)
            uv2 = cv2.remap(uv.astype("f"), xx, yy, cv2.INTER_LINEAR)
            mask = np.all((uv2 >= 0) & (uv2 <= 1), axis=2)
            rgba = np.zeros((4, h, w), dtype="uint8")
            if mask.any():
                bgr = cv2.remap(src, sx, None, cv2.INTER_CUBIC)
                bgr[~mask] = 0
                rgba[:3] = bgr[:, :, ::-1].transpose(2, 0, 1)
                rgba[3] = mask * 255
            dst.write(rgba, window=win)
    del src
    partial = final.with_suffix(".partial.tif")
    subprocess.run(
        [
            "gdal_translate",
            "-q",
            "-of",
            "COG",
            "-co",
            "COMPRESS=DEFLATE",
            "-co",
            "PREDICTOR=2",
            "-co",
            "BLOCKSIZE=512",
            "-co",
            "BIGTIFF=IF_SAFER",
            str(tmp),
            str(partial),
        ],
        check=True,
    )
    partial.replace(final)
    tmp.unlink()
    print(final, final.stat().st_size, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=int, choices=tuple(names))
    parser.add_argument("scan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    warp(args.sheet, args.scan, out)
