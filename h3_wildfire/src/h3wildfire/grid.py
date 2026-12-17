"""Build the pilot H3 cell table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import h3
from shapely.geometry import Point, Polygon, box


def _country_geometry(country_name: str):
    """Load a country polygon from Natural Earth (10m)."""
    import cartopy.io.shapereader as shpreader

    shapefile = shpreader.natural_earth(
        resolution="10m", category="cultural", name="admin_0_countries"
    )
    countries = gpd.read_file(shapefile)
    subset = countries[countries["NAME"] == country_name]
    if subset.empty:
        raise ValueError(f"Country not found in Natural Earth: {country_name}")
    return subset.geometry.iloc[0]


def cell_polygon(cell: str) -> Polygon:
    """Return an H3 cell polygon in (lon, lat) order."""
    boundary = h3.cell_to_boundary(cell)
    return Polygon([(lon, lat) for lat, lon in boundary])


def build_cells(cfg: dict[str, Any], filter_country: bool = True) -> gpd.GeoDataFrame:
    """Return the H3 cells inside the configured AOI and country."""
    min_lon, min_lat, max_lon, max_lat = cfg["aoi"]["bbox_wgs84"]
    resolution = int(cfg["h3"]["resolution"])
    aoi = box(min_lon, min_lat, max_lon, max_lat)

    # h3-py 4.x: convert a GeoJSON-like geometry to an H3 shape, then fill the
    # polygon with cells at the requested resolution. This includes cells whose
    # polygon intersects the AOI.
    shape = h3.geo_to_h3shape(aoi.__geo_interface__)
    cells = sorted(h3.h3shape_to_cells(shape, resolution))

    if filter_country:
        country = _country_geometry(cfg["aoi"]["country"])
        keep = []
        for cell in cells:
            lat, lon = h3.cell_to_latlng(cell)
            if country.contains(Point(lon, lat)):
                keep.append(cell)
        cells = keep

    rows = []
    for cell in cells:
        lat, lon = h3.cell_to_latlng(cell)
        rows.append(
            {
                "h3_cell": cell,
                "h3_res": resolution,
                "parent_h3_res4": h3.cell_to_parent(cell, 4),
                "lat": lat,
                "lon": lon,
                "geometry": cell_polygon(cell),
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def load_or_build_cells(cfg: dict[str, Any], force: bool = False) -> gpd.GeoDataFrame:
    path = Path(cfg["paths"]["grid"]) / f"{cfg['aoi']['name']}_res{cfg['h3']['resolution']}_cells.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return gpd.read_parquet(path)
    cells = build_cells(cfg)
    cells.to_parquet(path)
    return cells
