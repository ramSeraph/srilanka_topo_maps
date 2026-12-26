"""Rebuild the Murunkan coastal extension from the released JPEG.

Run georeference.py SOURCE_JPEG REFERENCE_COG OUTPUT_COG FOOTPRINT_JSON.
The reference COG supplies the established 5 m mosaic grid and interior pixels.
It may already contain a smaller coastal extension.
The coastal addition uses the same projective fit in Kandawala / Sri Lanka Grid.
"""
import argparse
import hashlib
import json
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import ColorInterp, Resampling
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
from shapely.geometry import Polygon, mapping

CONTROL = Path(__file__).with_name("outline.json")


def apply_matrix(matrix, pts):
    xy = np.column_stack([pts, np.ones(len(pts))]) @ matrix.T
    return xy[:, :2] / xy[:, 2:3]


def build(source, previous, output, footprint):
    data = json.loads(CONTROL.read_text())
    with source.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != data["source_sha256"]:
            raise ValueError("Input must be the released 1972 Stanford JPEG.")
    frame = np.array(data["frame_pixels"])
    native = np.array(data["frame_epsg5234"])
    # Centre the native control coordinates before using OpenCV's float32 inputs.
    centre = native.mean(axis=0)
    homography = cv2.getPerspectiveTransform(frame.astype("float32"), (native-centre).astype("float32"))
    homography = np.array([[1,0,centre[0]],[0,1,centre[1]],[0,0,1]]) @ homography
    edge = np.array(data["extension_west_edge_pixels_north_to_south"])
    y = data["rejoin_west_edge_y"]
    join = frame[0] + (frame[3]-frame[0]) * (y-frame[0,1]) / (frame[3,1]-frame[0,1])
    outline = np.vstack([frame, join, edge[::-1], frame[0]])
    to_wgs = Transformer.from_crs(5234, 4326, always_xy=True)
    outline_native = apply_matrix(homography, outline)
    lonlat = np.column_stack(to_wgs.transform(*outline_native.T))
    # Retain the original shared corner coordinates at their published precision.
    lonlat[:4] = np.column_stack(to_wgs.transform(*native.T))
    lonlat[-1] = lonlat[0]
    geom = Polygon(lonlat)
    if not geom.is_valid:
        raise ValueError("Invalid Murunkan cutline.")

    # Include a narrow overlap along the former western neatline for resampling.
    # Use frame interpolation to keep the right edge of the overlap inside the sheet.
    chip_polygon = np.vstack([frame[0], frame[0]+[35,0], join+[35,0], join, edge[::-1]])
    chip_native = apply_matrix(homography, chip_polygon)
    res = 5
    anchor_x, anchor_y = native[:,0].min(), native[:,1].max()
    left = anchor_x + (floor((chip_native[:,0].min()-anchor_x)/res)-3)*res
    top = anchor_y + (ceil((chip_native[:,1].max()-anchor_y)/res)+3)*res
    cols = ceil((chip_native[:,0].max()-left)/res)+4
    rows = ceil((top-chip_native[:,1].min())/res)+4
    with rasterio.open(source) as jpg:
        if [jpg.width,jpg.height] != data["image_size"]:
            raise ValueError("Unexpected JPEG dimensions.")
        xoff,yoff = np.floor(chip_polygon.min(axis=0)).astype(int)-4
        xmax,ymax = np.ceil(chip_polygon.max(axis=0)).astype(int)+5
        rgb = jpg.read(window=Window(xoff,yoff,xmax-xoff,ymax-yoff)).transpose(1,2,0)
    rgba = cv2.cvtColor(rgb,cv2.COLOR_RGB2RGBA)
    rgba[:,:,3] = 0
    cv2.fillPoly(mask := np.zeros(rgb.shape[:2],np.uint8),
                 [np.rint(chip_polygon-[xoff,yoff]).astype(np.int32)],255)
    rgba[:,:,3] = mask
    to_pixel = np.array([[1/res,0,-left/res],[0,-1/res,top/res],[0,0,1]])
    from_chip = np.array([[1,0,xoff],[0,1,yoff],[0,0,1]])
    warped = cv2.warpPerspective(rgba, to_pixel @ homography @ from_chip, (cols,rows))
    native_transform = from_origin(left,top,res,res)
    to_web = Transformer.from_crs(5234,3857,always_xy=True)
    wx,wy = to_web.transform(*chip_native.T)

    with rasterio.open(previous) as old, TemporaryDirectory(dir=output.parent) as cache:
        tr = old.transform
        if old.crs.to_epsg()!=3857 or old.count!=4 or (tr.a,tr.e)!=(5,-5):
            raise ValueError("Unexpected reference raster layout.")
        x0 = floor((min(wx)-tr.c)/res)-2
        x1 = ceil((max(wx)-tr.c)/res)+3
        y0 = floor((tr.f-max(wy))/res)-2
        y1 = ceil((tr.f-min(wy))/res)+3
        chip_transform = tr * rasterio.Affine.translation(x0,y0)
        added = np.zeros((4,y1-y0,x1-x0),np.uint8)
        reproject(np.ascontiguousarray(warped.transpose(2,0,1)), added,
                  src_transform=native_transform, src_crs="EPSG:5234",
                  dst_transform=chip_transform, dst_crs=old.crs,
                  src_alpha=4, dst_alpha=4, resampling=Resampling.bilinear)
        old_pixels = old.read(window=Window(x0,y0,x1-x0,y1-y0),boundless=True,fill_value=0)
        overlap = (old_pixels[3]==255) & (added[3]==255)
        difference = abs(old_pixels[:3,overlap].astype(float)-added[:3,overlap])
        if overlap.sum()<10000 or np.median(difference)>6 or difference.mean()>13:
            raise ValueError(f"Coastal strip misregistered: mean RGB error {difference.mean():.2f}")
        added_count = int(((old_pixels[3]==0)&(added[3]>0)).sum())
        if np.count_nonzero(added[3]) < 100000:
            raise ValueError("Rendered coastal strip unexpectedly small.")
        # Keep the existing raster samples on the established frame.
        keep = (old_pixels[3] >= added[3]) & (old_pixels[3] > 0)
        added[:,keep] = old_pixels[:,keep]
        start_x,start_y=min(0,x0),min(0,y0)
        new_transform = tr * rasterio.Affine.translation(start_x,start_y)
        width,height = max(old.width,x1)-start_x,max(old.height,y1)-start_y
        temp = Path(cache)/"merged.tif"
        with rasterio.open(temp,"w",driver="GTiff",width=width,height=height,count=4,
                           dtype="uint8",transform=new_transform,crs=old.crs,tiled=True,
                           compress="deflate",photometric="RGB") as dst:
            dst.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
            for _,w in old.block_windows(1):
                dst.write(old.read(window=w),window=Window(w.col_off-start_x,w.row_off-start_y,w.width,w.height))
            dst.write(added,window=Window(x0-start_x,y0-start_y,x1-x0,y1-y0))
        copy_raster(temp,output,driver="COG",COMPRESS="DEFLATE",BLOCKSIZE=512,RESAMPLING="AVERAGE")
    footprint.write_text(json.dumps(mapping(geom),indent=2)+"\n")
    print(f"Added {added_count:,} pixels at 5 m. Shared strip mean absolute RGB error {difference.mean():.2f}.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","previous","output","footprint"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    build(args.source,args.previous,args.output,args.footprint)
