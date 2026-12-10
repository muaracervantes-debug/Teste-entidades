use std::collections::HashMap;

use crate::core::World;

use super::{CollisionDetector, CollisionPair, DetectionError, detector::overlaps};

/// Broad phase por hash espacial com insercao do AABB completo de cada circulo.
/// A filtragem circular exata e feita antes de retornar os pares.
#[derive(Debug, Clone, Copy)]
pub struct SpatialHashDetector {
    cell_size: f32,
}

impl SpatialHashDetector {
    pub fn new(cell_size: f32) -> Result<Self, DetectionError> {
        if !cell_size.is_finite() || cell_size <= 0.0 {
            return Err(DetectionError::InvalidCellSize);
        }
        Ok(Self { cell_size })
    }

    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    fn cell_coord(value: f64, cell_size: f64) -> Result<i64, DetectionError> {
        let cell = (value / cell_size).floor();
        if !cell.is_finite() || cell < i64::MIN as f64 || cell >= i64::MAX as f64 {
            return Err(DetectionError::CellCoordinateOutOfRange);
        }
        Ok(cell as i64)
    }
}

/// Contadores internos para diagnosticar o custo da broadphase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialHashStats {
    pub occupied_cells: usize,
    pub total_insertions: usize,
    pub candidate_pairs: usize,
    pub confirmed_collisions: usize,
    pub max_cell_occupancy: usize,
}

impl SpatialHashDetector {
    /// Executa a deteccao e retorna contadores da estrutura espacial.
    pub fn detect_with_stats(
        &self,
        world: &World,
    ) -> Result<(Vec<CollisionPair>, SpatialHashStats), DetectionError> {
        let size = f64::from(self.cell_size);
        // A comparacao final de armazenamento selecionou N/16 como melhor
        // compromisso entre tempo de deteccao e volume de alocacoes.
        let mut cells: HashMap<(i64, i64), Vec<usize>> =
            HashMap::with_capacity(world.len() / 16);
        let mut bounds = Vec::with_capacity(world.len());
        let mut total_insertions = 0usize;

        for (index, agent) in world.agents().iter().enumerate() {
            let x = f64::from(agent.position.x);
            let y = f64::from(agent.position.y);
            let r = f64::from(agent.radius);
            let min_x = Self::cell_coord(x - r, size)?;
            let max_x = Self::cell_coord(x + r, size)?;
            let min_y = Self::cell_coord(y - r, size)?;
            let max_y = Self::cell_coord(y + r, size)?;
            bounds.push((min_x, max_x, min_y, max_y));

            let mut cx = min_x;
            loop {
                let mut cy = min_y;
                loop {
                    cells.entry((cx, cy)).or_default().push(index);
                    total_insertions = total_insertions.saturating_add(1);
                    if cy == max_y {
                        break;
                    }
                    cy = cy.checked_add(1).ok_or(DetectionError::CellRangeOverflow)?;
                }
                if cx == max_x {
                    break;
                }
                cx = cx.checked_add(1).ok_or(DetectionError::CellRangeOverflow)?;
            }
        }

        let max_cell_occupancy = cells.values().map(Vec::len).max().unwrap_or(0);
        let mut pairs = Vec::new();
        let mut candidate_pairs = 0usize;
        for (&(cell_x, cell_y), indices) in &cells {
            for i in 0..indices.len() {
                for j in (i + 1)..indices.len() {
                    let a = indices[i];
                    let b = indices[j];
                    let (a_min_x, _, a_min_y, _) = bounds[a];
                    let (b_min_x, _, b_min_y, _) = bounds[b];
                    if cell_x != a_min_x.max(b_min_x) || cell_y != a_min_y.max(b_min_y) {
                        continue;
                    }
                    candidate_pairs = candidate_pairs.saturating_add(1);
                    if overlaps(world, a, b) {
                        pairs.push(CollisionPair { a, b });
                    }
                }
            }
        }
        pairs.sort_unstable();
        let stats = SpatialHashStats {
            occupied_cells: cells.len(),
            total_insertions,
            candidate_pairs,
            confirmed_collisions: pairs.len(),
            max_cell_occupancy,
        };
        Ok((pairs, stats))
    }
}

impl CollisionDetector for SpatialHashDetector {
    fn detect(&self, world: &World) -> Result<Vec<CollisionPair>, DetectionError> {
        self.detect_with_stats(world).map(|(pairs, _)| pairs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::BruteForceDetector;
    use crate::core::{Agent, World};
    use glam::Vec2;

    fn assert_matches_reference(world: &World, cell_size: f32) {
        let expected = BruteForceDetector.detect(world).unwrap();
        let actual = SpatialHashDetector::new(cell_size)
            .unwrap()
            .detect(world)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn matches_brute_force_with_negative_coordinates_and_varied_radii() {
        let world = World::new(vec![
            Agent::new(Vec2::new(-10.0, -10.0), 7.0, 1.0),
            Agent::new(Vec2::new(-1.0, -10.0), 2.0, 1.0),
            Agent::new(Vec2::new(20.0, 20.0), 0.5, 1.0),
            Agent::new(Vec2::new(20.5, 20.0), 0.5, 1.0),
            Agent::new(Vec2::new(100.0, -100.0), 30.0, 1.0),
            Agent::new(Vec2::new(130.0, -100.0), 1.0, 1.0),
        ]);
        for cell_size in [
            0.25, 1.0, 5.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
        ] {
            assert_matches_reference(&world, cell_size);
        }
    }

    #[test]
    fn matches_reference_for_deterministic_random_worlds() {
        use crate::core::{UniformWorldConfig, WorldBounds};
        for seed in 0..12 {
            let config = UniformWorldConfig {
                agent_count: 180,
                radius: 3.5,
                inverse_mass: 1.0,
                bounds: WorldBounds::new(Vec2::splat(-250.0), Vec2::splat(250.0)).unwrap(),
                seed,
            };
            let world = World::uniform(config).unwrap();
            for cell_size in [
                1.0, 7.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
            ] {
                assert_matches_reference(&world, cell_size);
            }
        }
    }

    #[test]
    fn reports_consistent_spatial_hash_statistics() {
        let world = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 5.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 5.0, 1.0),
            Agent::new(Vec2::new(40.0, 40.0), 5.0, 1.0),
        ]);
        let (pairs, stats) = SpatialHashDetector::new(10.0)
            .unwrap()
            .detect_with_stats(&world)
            .unwrap();

        assert_eq!(stats.confirmed_collisions, pairs.len());
        assert_eq!(pairs, BruteForceDetector.detect(&world).unwrap());
        assert!(stats.candidate_pairs >= stats.confirmed_collisions);
        assert!(stats.occupied_cells > 0);
        assert!(stats.total_insertions >= world.len());
        assert!(stats.max_cell_occupancy > 0);
    }

    #[test]
    fn rejects_invalid_cell_sizes() {
        assert_eq!(
            SpatialHashDetector::new(0.0).unwrap_err(),
            DetectionError::InvalidCellSize
        );
        assert_eq!(
            SpatialHashDetector::new(f32::NAN).unwrap_err(),
            DetectionError::InvalidCellSize
        );
    }
}
