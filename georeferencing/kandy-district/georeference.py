"""Fit the tourist edition to its printed Kandawala graticule and clip the inner frame."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from pyproj import Transformer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scan', type=Path, help='9068 × 6846 pixel NLA scan')
parser.add_argument('output', type=Path, help='Directory for the GeoTIFF and fit report')
args = parser.parse_args()
work = args.output.resolve()
work.mkdir(exist_ok=True, parents=True)
scan = args.scan.resolve()
size = json.loads(subprocess.check_output(['gdalinfo','-json',str(scan)]))['size']
if size != [9068, 6846]:
    raise ValueError(f'Control pixels refer to a 9068 × 6846 scan. Received {size}.')
controls = json.loads(Path(__file__).with_name('controls.json').read_text())
points = np.array([r['pixel'] for r in controls])
longitude = np.array([r['side'] in ('north', 'south') for r in controls])
degrees = np.array([r['degrees'] for r in controls])
to_grid = Transformer.from_crs(4244, 5234, always_xy=True)
to_geo = Transformer.from_crs(5234, 4244, always_xy=True)
to_wgs = Transformer.from_crs(5234, 4326, always_xy=True)

def basis(pixels):
    x, y = ((np.asarray(pixels) - [4500, 3100]) / 1000).T
    return np.column_stack([np.ones_like(x), x, y, x*y])

def errors(coefficients):
    east, north = (basis(points) @ coefficients.reshape(4, 2)).T
    lon, lat = to_geo.transform(east, north)
    return np.where(longitude, (lon-degrees)*111320*np.cos(np.deg2rad(lat)), (lat-degrees)*110574)

def fit(mask):
    x, y = to_grid.transform(80.67, 7.28)
    coeff = np.array([[x,y],[5400.,0.],[0.,-5400.],[0.,0.]]).flatten()
    for _ in range(6):
        residual = errors(coeff)[mask]
        jacobian = np.column_stack([errors(coeff+unit)[mask]-residual for unit in np.eye(8)])
        step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        coeff += step
        if np.max(abs(step)) < .001:
            break
    return coeff.reshape(4, 2)

holdout = np.array([c['minute'] % 5 == 0 for c in controls])
held_errors = errors(fit(~holdout))[holdout]
if np.max(abs(held_errors)) > 100:
    raise ValueError(f'Printed five-minute tick error exceeds 100 m: {held_errors}')
coeff = fit(np.ones(len(points), dtype=bool))
corners = [[460,446],[8602,450],[8602,5735],[460,5739]]
ground = basis(corners) @ coeff
ring = [list(to_wgs.transform(*p)) for p in ground]
ring.append(ring[0])
feature = {'type':'Feature','properties':{'sheet_id':'kandy-district','sheet_name':'Kandy and District','source':'NLA','edition':'Second edition 1948, printed 1949','year':1949,'source_url':'https://nla.gov.au/nla.obj-375021402/view','status':'provisional','method':'Bilinear fit to printed Kandawala graticule bands','limitations':'Tourist edition with its own footprint. Check interior alignment independently.'},'geometry':{'type':'Polygon','coordinates':[ring]}}
(work/'footprint.geojson').write_text(json.dumps(feature,indent=2)+'\n')
report = {'controls':len(points),'holdout_marks':int(holdout.sum()),'holdout_axis_rms_m':float(np.sqrt(np.mean(held_errors**2))),'holdout_axis_max_m':float(max(abs(held_errors))),'frame_pixels':corners}
(work/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
print(report,flush=True)
# GDAL's second-order polynomial reproduces the bilinear transformation.
gcps = []
for px in [460,4500,8602]:
    for py in [446,3100,5739]:
        east,north=(basis([[px,py]]) @ coeff)[0]
        gcps.extend(['-gcp',str(px),str(py),str(east),str(north)])
vrt=work/'kandy.vrt'
subprocess.run(['gdal_translate','-q','-of','VRT','-a_srs','EPSG:5234',*gcps,str(scan),str(vrt)],check=True)
subprocess.run(['gdalwarp','-q','-overwrite','-order','2','-et','0','-t_srs','EPSG:3857','-tr','5','5','-cutline',str(work/'footprint.geojson'),'-crop_to_cutline','-dstalpha','-r','cubic','-co','TILED=YES','-co','COMPRESS=DEFLATE',str(vrt),str(work/'kandy-district-3857.tif')],check=True)
