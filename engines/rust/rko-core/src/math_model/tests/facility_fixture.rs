/// Build the four-variable facility plan used by the core worker-isolation tests.
fn sample_facility_plan() -> MathModelPlan {
    MathModelPlan {
        n_vars: 4,
        free_indices: vec![0, 1, 2, 3],
        base_values: vec![0.0; 4],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        is_integer: vec![true; 4],
        maximize: false,
        obj_coeffs: vec![10.0, 20.0, 2.0, 3.0],
        obj_constant: 0.0,
        quad_i: Vec::new(),
        quad_j: Vec::new(),
        quad_coeffs: Vec::new(),
        obj_lower: 0.0,
        obj_upper: 35.0,
        row_offsets: vec![0, 2, 4, 6],
        row_cols: vec![2, 3, 2, 0, 3, 1],
        row_coeffs: vec![1.0, 1.0, 1.0, -1.0, 1.0, -1.0],
        row_constants: vec![0.0, 0.0, 0.0],
        row_lower: vec![1.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
        row_upper: vec![1.0, 0.0, 0.0],
        row_lower_tol: vec![1e-9, 0.0, 0.0],
        row_upper_tol: vec![1e-9, 1e-9, 1e-9],
        row_scales: vec![2.0, 2.0, 2.0],
        scoring: MathScoring::WeightedPenalty(1000.0),
    }
}
