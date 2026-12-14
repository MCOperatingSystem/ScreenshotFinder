//! Values produced by running the real 26.4 client classes (`Mth.getSeed`,
//! `SingleThreadedRandomSource.nextInt`) plus `java.util.Random` for the
//! older algorithms. Columns:
//! x, y, z, getSeed, nextInt(4), nextInt(3), nextInt(7),
//! abs((int)nextLong) % 4, legacy % 4, offset x, offset y, offset z nibbles.

use ssf_core::rng::{self, Algo};

#[test]
fn matches_game_classes() {
    let rows: Vec<Vec<i64>> = serde_json::from_str(include_str!("vectors.json")).unwrap();
    assert_eq!(rows.len(), 400);
    for r in rows {
        let (x, y, z) = (r[0] as i32, r[1] as i32, r[2] as i32);
        assert_eq!(rng::get_seed(x, y, z), r[3], "getSeed {x} {y} {z}");
        assert_eq!(rng::weight_slot(Algo::NextInt, x, y, z, 4) as i64, r[4]);
        assert_eq!(rng::weight_slot(Algo::NextInt, x, y, z, 3) as i64, r[5]);
        assert_eq!(rng::weight_slot(Algo::NextInt, x, y, z, 7) as i64, r[6]);
        assert_eq!(rng::weight_slot(Algo::NextLong, x, y, z, 4) as i64, r[7]);
        assert_eq!(rng::weight_slot(Algo::Legacy, x, y, z, 4) as i64, r[8]);
        let (a, b, c) = rng::offset_nibbles(x, z);
        assert_eq!((a as i64, b as i64, c as i64), (r[9], r[10], r[11]));
    }
}
