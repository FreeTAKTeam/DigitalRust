//! A small, local square grid anchored to real geographic coordinates.
//! This is a display/integration projection, not navigation or terrain modelling.
#[cfg(test)]
const EARTH_RADIUS_M: f64 = 6_371_008.8;
const MAX_OFFSET_M: f64 = 10_000.0;

/// The origin is the south-west corner of cell (0, 0), in WGS84 degrees.
#[derive(Debug, Clone, Copy)]
pub struct GeoGrid {
    lat: f64,
    lon: f64,
    cell_m: f64,
}
impl GeoGrid {
    pub fn new(lat: f64, lon: f64, cell_m: f64) -> Result<Self, &'static str> {
        if !lat.is_finite()
            || !lon.is_finite()
            || !cell_m.is_finite()
            || !(-80.0..=80.0).contains(&lat)
            || !(-180.0..=180.0).contains(&lon)
            || !(0.0..=MAX_OFFSET_M).contains(&cell_m)
            || cell_m == 0.0
        {
            return Err("invalid geographic grid origin or cell size");
        }
        Ok(Self { lat, lon, cell_m })
    }

    /// A marker location 500 km southwest of the exercise origin.
    pub fn removal_position(&self) -> Result<(f64, f64), &'static str> {
        let origin =
            r3akt_map_core::Position::new(self.lat, self.lon).map_err(|_| "invalid origin")?;
        let p = r3akt_map_core::sensor_geometry::destination(origin, 225.0, 500_000.0)?;
        Ok((p.lat(), p.lon()))
    }
    /// Project the centre of a non-negative cell; x is east and y is north.
    /// Uses a spherical local azimuthal equidistant projection, bounded to 10 km.
    pub fn cell_center(&self, x: i64, y: i64) -> Result<(f64, f64), &'static str> {
        if x < 0 || y < 0 {
            return Err("negative cell coordinate");
        }
        let east = (x as f64 + 0.5) * self.cell_m;
        let north = (y as f64 + 0.5) * self.cell_m;
        let distance = east.hypot(north);
        if !distance.is_finite() || distance > MAX_OFFSET_M {
            return Err("cell is outside the local projection");
        }
        let origin =
            r3akt_map_core::Position::new(self.lat, self.lon).map_err(|_| "invalid origin")?;
        let bearing = east.atan2(north).to_degrees();
        let position = r3akt_map_core::sensor_geometry::destination(origin, bearing, distance)?;
        Ok((position.lat(), position.lon()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn square_steps_move_east_and_north_by_about_one_cell() {
        let grid = GeoGrid::new(44.65, -63.58, 100.0).unwrap();
        let (lat, lon) = grid.cell_center(0, 0).unwrap();
        let (east_lat, east_lon) = grid.cell_center(1, 0).unwrap();
        let (north_lat, north_lon) = grid.cell_center(0, 1).unwrap();
        assert!((east_lat - lat).abs() < 0.00001);
        assert!((north_lon - lon).abs() < 0.00001);
        let east_m = (east_lon - lon).to_radians() * EARTH_RADIUS_M * lat.to_radians().cos();
        let north_m = (north_lat - lat).to_radians() * EARTH_RADIUS_M;
        assert!((east_m - 100.0).abs() < 0.1);
        assert!((north_m - 100.0).abs() < 0.1);
    }
    #[test]
    fn rejects_invalid_and_distant_cells_and_wraps_longitude() {
        assert!(GeoGrid::new(f64::NAN, 0.0, 1.0).is_err());
        assert!(GeoGrid::new(81.0, 0.0, 1.0).is_err());
        assert!(GeoGrid::new(0.0, 0.0, 0.0).is_err());
        let grid = GeoGrid::new(0.0, 179.9999, 100.0).unwrap();
        assert!(grid.cell_center(-1, 0).is_err());
        assert!(grid.cell_center(100, 0).is_err());
        assert!(grid.cell_center(0, 0).unwrap().1 < -179.0);
    }
}
