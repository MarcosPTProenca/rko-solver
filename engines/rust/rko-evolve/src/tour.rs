//! Fixed reference tour of a Euclidean TSP instance.
//!
//! Objective:
//! - Give each sealed TSP instance one tour length that no decoder influences.
//!
//! Technical approach:
//! - A nearest-neighbour tour from every city, each improved by 2-opt and Or-opt moves of
//!   segments of one to three cities until neither finds a shorter tour; the shortest wins.
//!
//! Flow (pseudocode):
//! 1. Compute the rounded `EUC_2D` distances.
//! 2. For each start city, build and improve a tour.
//! 3. Keep the smallest length.
//!
//! Important criteria:
//! - Deterministic: no random numbers, ties by city index.
//! - The result is a good tour, not an optimum, so a gap to it may be negative.
//!
//! Inputs/Outputs:
//! - Input: city coordinates.
//! - Output: the shortest length that was found.

/// Longest segment that an Or-opt move carries.
const SEGMENT: usize = 3;

/// Symmetric distance matrix.
struct Distances {
    /// Number of cities.
    cities: usize,
    /// Row-major rounded distances.
    values: Vec<u32>,
}

impl Distances {
    /// Computes the TSPLIB `EUC_2D` distances.
    fn new(coordinates: &[(u32, u32)]) -> Self {
        let edge = |from: (u32, u32), to: (u32, u32)| {
            let dx = f64::from(from.0) - f64::from(to.0);
            let dy = f64::from(from.1) - f64::from(to.1);
            ((dx * dx + dy * dy).sqrt() + 0.5) as u32
        };
        let values = coordinates
            .iter()
            .flat_map(|&from| coordinates.iter().map(move |&to| edge(from, to)))
            .collect();
        Self {
            cities: coordinates.len(),
            values,
        }
    }

    /// Distance between two cities.
    fn between(&self, from: usize, to: usize) -> u64 {
        u64::from(self.values[from * self.cities + to])
    }

    /// Length of a closed tour.
    fn length(&self, tour: &[usize]) -> u64 {
        let next = tour.iter().cycle().skip(1);
        tour.iter()
            .zip(next)
            .map(|(&from, &to)| self.between(from, to))
            .sum()
    }

    /// Tour that always moves to the closest city not yet visited.
    fn nearest_neighbour(&self, start: usize) -> Vec<usize> {
        let mut visited = vec![false; self.cities];
        let mut tour = Vec::with_capacity(self.cities);
        let mut current = start;
        loop {
            visited[current] = true;
            tour.push(current);
            let open = (0..self.cities).filter(|&city| !visited[city]);
            match open.min_by_key(|&city| self.between(current, city)) {
                Some(next) => current = next,
                None => return tour,
            }
        }
    }

    /// Reverses every segment that shortens the tour; returns whether one did.
    fn two_opt(&self, tour: &mut [usize]) -> bool {
        let cities = tour.len();
        let mut improved = false;
        for first in 0..cities - 1 {
            for last in first + 2..cities {
                let (a, b) = (tour[first], tour[first + 1]);
                let (c, d) = (tour[last], tour[(last + 1) % cities]);
                if self.between(a, c) + self.between(b, d) < self.between(a, b) + self.between(c, d)
                {
                    tour[first + 1..=last].reverse();
                    improved = true;
                }
            }
        }
        improved
    }

    /// Moves the segment at `start` to the first place that shortens the tour.
    fn move_segment(&self, tour: &mut [usize], start: usize, length: usize) -> bool {
        let cities = tour.len();
        tour.rotate_left(start);
        let (first, last) = (tour[0], tour[length - 1]);
        let (previous, following) = (tour[cities - 1], tour[length]);
        let removed = self.between(previous, first) + self.between(last, following);
        let closing = self.between(previous, following);
        let target = (length..cities - 1).find(|&at| {
            let (left, right) = (tour[at], tour[at + 1]);
            let joined = self.between(left, right);
            let forward = self.between(left, first) + self.between(last, right);
            let backward = self.between(left, last) + self.between(first, right);
            forward.min(backward) + closing < joined + removed
        });
        let Some(at) = target else {
            tour.rotate_right(start);
            return false;
        };
        let (left, right) = (tour[at], tour[at + 1]);
        let reverse = self.between(left, last) + self.between(first, right)
            < self.between(left, first) + self.between(last, right);
        if reverse {
            tour[..length].reverse();
        }
        tour[..=at].rotate_left(length);
        tour.rotate_right(start);
        true
    }

    /// Applies every improving Or-opt move; returns whether one was found.
    fn or_opt(&self, tour: &mut [usize]) -> bool {
        let mut improved = false;
        for length in 1..=SEGMENT.min(tour.len().saturating_sub(3)) {
            for start in 0..tour.len() {
                improved |= self.move_segment(tour, start, length);
            }
        }
        improved
    }

    /// Local optimum of both neighbourhoods reached from one start city.
    fn improved(&self, start: usize) -> u64 {
        let mut tour = self.nearest_neighbour(start);
        while self.two_opt(&mut tour) | self.or_opt(&mut tour) {}
        self.length(&tour)
    }
}

/// Shortest tour length of the multistart search.
///
/// # Errors
///
/// Returns a message for fewer than four cities.
pub fn reference_length(coordinates: &[(u32, u32)]) -> Result<u64, String> {
    if coordinates.len() < 4 {
        return Err("a TSP reference needs at least four cities".to_owned());
    }
    let distances = Distances::new(coordinates);
    (0..coordinates.len())
        .map(|start| distances.improved(start))
        .min()
        .ok_or_else(|| "no tour was built".to_owned())
}
