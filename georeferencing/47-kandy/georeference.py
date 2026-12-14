"""Warp the Wageningen sheet 47 scan onto the shared Sri Lanka sheet grid.

Run with the scan path and an output directory containing controls.json.
Controls are in source pixel centres. World coordinates are in metres.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import ColorInterp
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin

EDGES = [(0, 1), (1, 2), (3, 2), (0, 3)]
GEOGRAPHIC = Transformer.from_crs(5234, 4244, always_xy=True)
MERCATOR = Transformer.from_crs(5234, 3857, always_xy=True)
NATIVE = Transformer.from_crs(3857, 5234, always_xy=True)
WGS84 = Transformer.from_crs(5234, 4326, always_xy=True)
RES = 5


def minute_values(quad, edge, fraction):
    a, b = quad[list(EDGES[edge])]
    xy = a + np.asarray(fraction)[..., None] * (b - a)
    return 60 * np.asarray(GEOGRAPHIC.transform(*xy.T)[edge % 2])


def edge_curves(data, quad, omit=None):
    corners = np.array(data['corners'])
    curves, knots = [], []
    for e, (start, end) in enumerate(EDGES):
        edge = data['edges'][e]
        t = np.linspace(0, 1, 257)
        minutes = minute_values(quad, e, t)
        if minutes[0] > minutes[-1]:
            minutes, t = minutes[::-1], t[::-1]
        pairs = [(0., 0.), (1., 1.)]
        for obs in edge['controls']:
            if omit is None or obs['minute'] % 5 != omit:
                ground = np.interp(obs['minute'], minutes, t)
                if not 0 < ground < 1:
                    raise ValueError('Control outside sheet edge')
                pairs.append((ground, obs['frac']))
        ground, scan = np.array(sorted(pairs)).T
        if not np.all(np.diff(scan) > 0):
            raise ValueError('Non-monotone edge controls')
        knots.append((ground, scan))
        rail = np.array(edge['rail'])
        origin, unit, normal = (np.array(edge[k]) for k in ('start', 'unit', 'normal'))
        def raw(t, ground=ground, scan=scan, rail=rail, origin=origin, unit=unit,
                normal=normal, length=edge['length']):
            along = length * np.interp(t, ground, scan)
            return origin + unit*along[..., None] + normal*np.interp(along, *rail.T)[..., None]
        first, last = corners[start]-raw(0.), corners[end]-raw(1.)
        def curve(t, raw=raw, first=first, last=last):
            t = np.asarray(t)
            return raw(t) + (1-t)[..., None]*first + t[..., None]*last
        curves.append(curve)
    return curves, knots


def measure_fit(data, quad):
    obs = [(e, c) for e, edge in enumerate(data['edges']) for c in edge['controls']]
    def residual(q):
        return np.array([(minute_values(q, e, c['frac'])-c['minute'])*1843
                         * (np.cos(np.deg2rad(7.2)) if e % 2 == 0 else 1) for e,c in obs])
    independent = quad.copy()
    for _ in range(4):
        err = residual(independent)
        jac = np.stack([residual(independent+d.reshape(4,2))-err for d in np.eye(8)],axis=1)
        independent += np.linalg.lstsq(jac, -err, rcond=None)[0].reshape(4,2)
    held = []
    for fold in range(5):
        _, knots = edge_curves(data, quad, omit=fold)
        for e,c in obs:
            if c['minute'] % 5 == fold:
                ground, scan = knots[e]
                t = np.interp(c['frac'], scan, ground)
                error = (minute_values(quad,e,t)-c['minute'])*1843
                held.append(error*(np.cos(np.deg2rad(7.2)) if e % 2 == 0 else 1))
    return dict(controls=len(obs), controls_per_edge=[len(e['controls']) for e in data['edges']],
                cross_validation='Every fifth minute withheld in each of five folds. Errors along the labelled axis.',
                held_out_rms_m=float(np.sqrt(np.mean(np.square(held)))),
                held_out_p90_m=float(np.percentile(np.abs(held),90)),
                held_out_max_m=float(np.max(np.abs(held))),
                independent_minus_shared_corners_m=(independent-quad).round(2).tolist(),
                inner_corners_px=data['corners'], shared_native_corners_m=quad.tolist())


def warp(source, out):
    data = json.loads((out/'controls.json').read_text())
    quad, corners = np.array(data['neighbor_quad']), np.array(data['corners'])
    curves, _ = edge_curves(data, quad)
    fit = measure_fit(data, quad)
    if fit['held_out_rms_m'] > 35 or fit['held_out_max_m'] > 110:
        raise ValueError(f'Inspect the graticule fit: {fit}')
    print(fit, flush=True)
    ring = np.concatenate([a + (b-a)*np.arange(64)[:, None]/64
                           for a,b in zip(quad,np.roll(quad,-1,axis=0))])
    ring = np.vstack([ring,ring[0]])
    mx,my = MERCATOR.transform(*ring.T)
    west,north = np.floor(min(mx)/RES)*RES, np.ceil(max(my)/RES)*RES
    width,height = int(np.ceil(max(mx)/RES)-west/RES),int(north/RES-np.floor(min(my)/RES))
    span_x, span_y = quad[1]-quad[0],quad[3]-quad[0]
    cross = quad[0]+quad[2]-quad[1]-quad[3]
    inverse = np.linalg.inv(np.column_stack((span_x,span_y)))
    original=cv2.imread(str(source),cv2.IMREAD_COLOR)
    if original is None or list(original.shape[1::-1])!=data['image_size']:
        raise ValueError('Source dimensions differ from measured scan')
    profile=dict(driver='GTiff',width=width,height=height,count=4,dtype='uint8',crs='EPSG:3857',
                 transform=from_origin(west,north,RES,RES),tiled=True,blockxsize=512,blockysize=512,
                 compress='lzw',predictor=2,photometric='RGB')
    working=out/'47-kandy-render.tmp.tif'
    cog=out/'47-kandy-cog.tmp.tif'
    with rasterio.Env(GDAL_CACHEMAX=64000000),rasterio.open(working,'w',**profile) as dst:
        dst.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
        dst.update_tags(SHEET='47',SOURCE='ISRIC, Wageningen University & Research',
                        SOURCE_URL='https://edepot.wur.nl/486873',SOURCE_DATUM='Kandawala',
                        REVISION_YEAR='1972',PRINT_YEAR='1973')
        for _,win in dst.block_windows(1):
            w,h=win.width,win.height
            gy,gx=np.mgrid[:(h+7)//8+1,:(w+7)//8+1]
            east,northing=NATIVE.transform(west+RES*(win.col_off+gx*8+.5),
                                           north-RES*(win.row_off+gy*8+.5))
            delta=np.stack([east,northing],axis=-1)-quad[0]
            uv=delta@inverse.T
            for _ in range(4):
                uv=(delta-uv[...,0:1]*uv[...,1:2]*cross)@inverse.T
            u,v=uv[...,0],uv[...,1]; U,V=u[...,None],v[...,None]
            bilinear=(1-V)*((1-U)*corners[0]+U*corners[1])+V*((1-U)*corners[3]+U*corners[2])
            xy=(1-V)*curves[0](u)+V*curves[2](u)+(1-U)*curves[3](v)+U*curves[1](v)-bilinear
            yy,xx=np.mgrid[:h,:w].astype('f')/8
            srcpx=cv2.remap(xy.astype('f'),xx,yy,cv2.INTER_LINEAR)
            maskuv=cv2.remap(uv.astype('f'),xx,yy,cv2.INTER_LINEAR)
            mask=np.all((maskuv>=0)&(maskuv<=1),axis=2)
            rgba=np.zeros((4,h,w),dtype=np.uint8)
            if mask.any():
                bgr=cv2.remap(original,srcpx,None,cv2.INTER_CUBIC)
                bgr[~mask]=0
                rgba[:3]=bgr[:,:,::-1].transpose(2,0,1)
                rgba[3]=mask*255
            dst.write(rgba,window=win)
    del original
    copy_raster(working,cog,driver='COG',compress='DEFLATE',predictor=2,blocksize=512)
    cog.replace(out/'47-kandy-3857.tif')
    working.unlink()
    feature=dict(type='Feature',geometry=dict(type='Polygon',coordinates=[np.column_stack(WGS84.transform(*ring.T)).tolist()]),
                 properties=dict(sheet_id=47,sheet_name='KANDY',source='ISRIC, Wageningen University & Research',
                                 source_url='https://edepot.wur.nl/486873',edition='Revised 1972, printed 1973',
                                 year=1973,revision_year=1972,print_year=1973,status='provisional',
                                 method='Graticule-constrained warp to shared Kandawala sheet corners'))
    (out/'footprint.geojson').write_text(json.dumps(feature,indent=2)+'\n')
    (out/'fit.json').write_text(json.dumps(fit,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output_dir',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    warp(args.source,args.output_dir)
