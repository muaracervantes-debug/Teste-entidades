/// Par de agentes em colisao. Os indices sao sempre normalizados (a < b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CollisionPair {
    pub a: usize,
    pub b: usize,
}

impl CollisionPair {
    pub fn new(a: usize, b: usize) -> Option<Self> {
        if a == b {
            None
        } else if a < b {
            Some(Self { a, b })
        } else {
            Some(Self { a: b, b: a })
        }
    }
}
