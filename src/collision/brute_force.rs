use crate::core::World;

use super::{CollisionPair, CollisionDetector, DetectionError, detector::overlaps};

/// Detector O(n^2), usado como referencia exata para validar estruturas espaciais.
#[derive(Debug, Default, Clone, Copy)]
pub struct BruteForceDetector;

impl CollisionDetector for BruteForceDetector {
    fn detect(&self, world: &World) -> Result<Vec<CollisionPair>, DetectionError> {
        let count = world.len();
        let mut pairs = Vec::new();
        for a in 0..count {
            for b in (a + 1)..count {
                if overlaps(world, a, b) {
                    pairs.push(CollisionPair { a, b });
                }
            }
        }
        Ok(pairs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use crate::core::Agent;

    #[test]
    fn detects_overlap_but_not_tangency_or_self_pairs() {
        let world = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(3.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 0.0, 1.0),
        ]);
        let pairs = BruteForceDetector.detect(&world).unwrap();
        assert_eq!(pairs, vec![CollisionPair { a: 0, b: 1 }]);
    }
}
