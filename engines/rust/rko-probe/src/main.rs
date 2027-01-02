//! Count native allocation requests attributable to compiled evaluation.
//!
//! Objective:
//! - Show that warmed compiled evaluation makes no heap allocation request, and report the
//!   one-time allocation of each worker's first evaluation separately.
//! - Report allocations and waits of the whole search loop through `search_loop`.
//!
//! Approach:
//! - Wrap the system allocator with per-thread counters in this crate, because `rko-core` forbids
//!   `unsafe` and a `GlobalAlloc` implementation requires it.
//! - A positive control allocates one 64-byte box and must be counted as one request.
//!
//! Flow:
//! 1. Run the control and require exactly one request of 64 bytes.
//! 2. Compile a facility model and a tour decoder.
//! 3. For 1, 2 and 4 workers, release all workers at a barrier, time the first evaluation, then
//!    evaluate 2,048 warmed candidates and require zero requests.
//!
//! Criteria:
//! - Only the evaluation region is counted, not thread startup or result conversion.
//! - Any warmed request makes the process panic with a nonzero exit status.
//!
//! Inputs/Outputs:
//! - Input: The core unit-test fixtures, included from `rko-core` so both share one definition.
//! - Output: One text row per worker with cold and warmed request and byte counts.

use rko_core::math_model::{CompiledMathModel, MathModelPlan, MathScoring};
use rko_core::problem::Problem;
use rko_core::program_ir::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::thread;

mod search_loop;

include!("../../rko-core/src/math_model/tests/facility_fixture.rs");
include!("../../rko-core/src/program_ir/tests/tour_fixture.rs");

/// Track allocation and reallocation requests for the current measured thread.
struct Probe;

thread_local! {
    static TRACK: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Increment the active worker's request count and bytes.
fn record(size: usize) {
    let _ = TRACK.try_with(|track| {
        if let Some((count, bytes)) = track.get() {
            track.set(Some((count + 1, bytes + size)));
        }
    });
}

unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Probe = Probe;

/// Return the action's result and allocation statistics for this thread.
fn measure<T>(action: impl FnOnce() -> T) -> (T, (usize, usize)) {
    TRACK.set(Some((0, 0)));
    let result = action();
    (result, TRACK.replace(None).unwrap())
}

/// Record first evaluation and 2,048 warmed evaluations per worker.
fn run(problem: &dyn Problem, name: &str, cases: [([f64; 4], f64); 2], workers: usize) {
    let barrier = std::sync::Barrier::new(workers);
    thread::scope(|scope| {
        for worker in 0..workers {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                let (score, cold) = measure(|| problem.evaluate(black_box(&cases[worker % 2].0)));
                assert_eq!(score, cases[worker % 2].1);
                let ((), warm) = measure(|| {
                    for iteration in 0..2048 {
                        let (keys, expected) = &cases[(worker + iteration) % 2];
                        assert_eq!(black_box(problem.evaluate(black_box(keys))), *expected);
                    }
                });
                println!("{name},workers={workers},worker={worker},cold_requests={},cold_bytes={},warm_evals=2048,warm_requests={},warm_bytes={}", cold.0, cold.1, warm.0, warm.1);
                assert_eq!(warm, (0, 0));
            });
        }
    });
}

/// Run both probes: compiled evaluation first, then whole search workers.
fn main() {
    let (model, program) = evaluation_probe();
    search_loop::report(&model, "math_model");
    search_loop::report(&program, "decoder_program");
}

/// Validate the counter and compare cold and warmed compiled evaluations.
fn evaluation_probe() -> (CompiledMathModel, CompiledDecoderProgram) {
    let (_control, allocated) = measure(|| black_box(Box::new(black_box([0_u8; 64]))));
    println!(
        "positive_control,requests={},bytes={}",
        allocated.0, allocated.1
    );
    assert_eq!(allocated, (1, 64));
    let model = CompiledMathModel::new(sample_facility_plan()).unwrap();
    let program = tour_decoder();
    for workers in [1, 2, 4] {
        run(
            &model,
            "math_model",
            [([1.0, 0.0, 1.0, 0.0], 12.0), ([0.0, 1.0, 0.0, 1.0], 23.0)],
            workers,
        );
        run(
            &program,
            "decoder_program",
            [([0.0, 0.9, -0.0, 0.5], 21.0), ([0.0, 0.2, 0.4, 0.6], 22.0)],
            workers,
        );
    }
    (model, program)
}

#[cfg(test)]
mod tests {
    //! Regression check for warmed evaluation at one, two and four workers.

    /// The probe asserts its control and zero warmed requests itself.
    #[test]
    fn warmed_evaluation_allocates_nothing() {
        super::evaluation_probe();
    }
}
