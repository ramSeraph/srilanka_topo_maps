# Sri Lanka 1:63k

These topographic maps were printed at 1:63,360 (one inch to one mile). Across the 69 selected scans, 41 headings use *Ceylon* and 28 use *Sri Lanka*.

The mosaic combines 68 standard survey sheets and the National Library of Australia’s *Kandy and District* tourist edition (printed 1949). The tourist map fills part of the Kandy gap. Standard sheets take priority wherever the scans overlap. [Open the map](https://ramseraph.github.io/srilanka_topo_maps/)

The map index and catalogue cover the 69 scans used in the mosaic. The catalogue includes a preview, the source record and downloads for each sheet. [Browse the catalogue](https://ramseraph.github.io/srilanka_topo_maps/catalogue/)

## Downloads

- [Source sheets at the resolution used for georeferencing (JPEG)](https://github.com/ramSeraph/srilanka_topo_maps/releases/tag/63k-orig)
- [Georeferenced sheets in Web Mercator (GeoTIFF)](https://github.com/ramSeraph/srilanka_topo_maps/releases/tag/63k-georef)
- [National mosaic through zoom 14 (PMTiles)](https://github.com/ramSeraph/srilanka_topo_maps/releases/tag/ceylon-one-inch-v1)

Each footprint records the selected copy’s year as an integer in `year`. For a reprint this is the printing year. The `edition` field preserves the source description, including earlier revision or edition dates where known. [Sheet index](docs/index.geojson) · [Bounds](docs/bounds.geojson)

The mosaic uses Stanford scans where available and National Library of Australia scans otherwise. Printed controls were fitted in Kandawala and the rasters warped to Web Mercator. The PMTiles archive uses `topo_map_processor` and the half-resolution scans through zoom 14. Placement and cutlines remain provisional.
