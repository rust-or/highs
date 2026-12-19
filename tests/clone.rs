use highs::{
    Col, ColProblem, HessianFormat, HighsModelStatus, LinearObjective, Model, RowProblem, Sense,
};

/// max x + 2y s.t. 3x + y <= 6, solved: x = 0, y = 6
fn solved_lp() -> (Model, Col) {
    let mut pb = RowProblem::new();
    let x = pb.add_column(1., 0..);
    let y = pb.add_column(2., 0..);
    pb.add_row(..=6., [(x, 3.), (y, 1.)]);
    let solved = pb.optimise(Sense::Maximise).solve();
    assert_eq!(solved.get_solution().columns(), &[0., 6.]);
    (Model::from(solved), x)
}

#[test]
fn clone_preserves_lp_and_basis() {
    let (model, _) = solved_lp();
    let mut clone = model.clone();
    assert_eq!((clone.num_cols(), clone.num_rows()), (2, 1));
    // Without presolve, only a copied basis lets simplex finish without iterating.
    clone.set_option("presolve", "off");
    let solved = clone.solve();
    assert_eq!(solved.status(), HighsModelStatus::Optimal);
    assert_eq!(solved.get_solution().columns(), &[0., 6.]);
    assert_eq!(solved.simplex_iteration_count(), 0);
}

#[test]
fn clone_is_independent() {
    let (model, x) = solved_lp();
    let mut clone = model.clone();
    clone.change_column_bounds(x, 1..);
    assert_eq!(clone.solve().objective_value(), 7.);
    assert_eq!(model.solve().get_solution().columns(), &[0., 6.]);
}

#[test]
fn clone_after_modification() {
    let (mut model, x) = solved_lp();
    model.change_column_bounds(x, 1..);
    let solved = model.clone().solve();
    assert_eq!(solved.get_solution().columns(), &[1., 3.]);
}

#[test]
fn clone_before_solve() {
    let mut pb = RowProblem::new();
    pb.add_column(1., 0..10);
    let model = pb.optimise(Sense::Maximise);
    let solved = model.clone().solve();
    assert_eq!(solved.status(), HighsModelStatus::Optimal);
    assert_eq!(solved.get_solution().columns(), &[10.]);
}

#[test]
fn clone_preserves_integrality() {
    // max x + 2y  s.t.  x + y <= 3.5,  x - y >= 1,  y integer.
    // The LP relaxation optimum is (2.25, 1.25), the MIP one (2.5, 1).
    let mut pb = ColProblem::new();
    let c1 = pb.add_row(..3.5);
    let c2 = pb.add_row(1..);
    pb.add_column(1., 0.., [(c1, 1.), (c2, 1.)]);
    pb.add_integer_column(2., 0.., [(c1, 1.), (c2, -1.)]);
    let model = pb.optimise(Sense::Maximise);
    let solved = model.clone().solve();
    assert_eq!(solved.get_solution().columns(), &[2.5, 1.]);
}

#[test]
fn clone_preserves_hessian() {
    // min 0.5 x^2 - x  s.t.  0 <= x <= 10: optimum at x = 1 (x = 10 without the Hessian).
    let mut pb = RowProblem::new();
    pb.add_column(-1., 0..10);
    let mut model = pb.optimise(Sense::Minimise);
    model.pass_hessian(HessianFormat::Triangular, [[(0, 1.)]]);
    let solved = model.clone().solve();
    let x = solved.get_solution().columns()[0];
    assert!((x - 1.).abs() < 1e-6, "x = {x}");
}

#[test]
fn clone_preserves_semi_variables() {
    // x in {0} U [5, 10] with x <= 7.5: minimising gives x = 0 (x = 5 if the semi-variable type
    // were lost), and maximising gives x = 7.5 if x is semi-continuous, x = 7 if semi-integer.
    for semi_integer in [false, true] {
        let max = if semi_integer { 7. } else { 7.5 };
        for (sense, expected) in [(Sense::Minimise, 0.), (Sense::Maximise, max)] {
            let mut model = ColProblem::new().optimise(sense);
            let x = if semi_integer {
                model.add_semi_integer_column(1., 5.0..=10.0, [])
            } else {
                model.add_semi_continuous_column(1., 5.0..=10.0, [])
            };
            model.add_row(..=7.5, [(x, 1.)]);
            let before_solve = model.clone().solve();
            let after_solve = Model::from(model.solve()).clone().solve();
            for solved in [before_solve, after_solve] {
                let x = solved.get_solution().columns()[0];
                assert_eq!(x, expected, "semi_integer: {semi_integer}, {sense:?}");
            }
        }
    }
}

/// 2 columns and one extra linear objective with 2 coefficients, maximising x
fn model_with_extra_objective() -> Model {
    let mut pb = RowProblem::new();
    let x = pb.add_column(1., 0..=1);
    let y = pb.add_column(0., 0..=1);
    pb.add_row(1.., [(x, 1.), (y, 1.)]);
    let mut model = pb.optimise(Sense::Minimise);
    let mut max_x = LinearObjective::new(vec![1., 0.]);
    max_x.weight = -1.;
    model.try_add_linear_objective(max_x).unwrap();
    model
}

#[test]
fn clone_preserves_linear_objectives() {
    // Column costs alone give (0, 1); the blended objectives give (1, 0).
    let mut model = model_with_extra_objective();
    model.set_option("blend_multi_objectives", true);
    let mut clone = model.clone();
    clone.set_option("blend_multi_objectives", true);
    assert_eq!(model.solve().get_solution().columns(), &[1., 0.]);
    assert_eq!(clone.solve().get_solution().columns(), &[1., 0.]);
}

/// `overwrite` clears the linear objectives, so the clone must not get them back from the cache.
#[test]
fn overwrite_then_clone() {
    let mut model = model_with_extra_objective();
    // min 0.5x + y: optimum at (0, 0), or (1, 0) if blended with the stale objective maximising x
    let mut pb = RowProblem::new();
    pb.add_column(0.5, 0..=1);
    pb.add_column(1., 0..=1);
    model.overwrite(pb);
    model.set_option("blend_multi_objectives", true);
    let mut clone = model.clone();
    clone.set_option("blend_multi_objectives", true);
    assert_eq!(model.solve().get_solution().columns(), &[0., 0.]);
    assert_eq!(clone.solve().get_solution().columns(), &[0., 0.]);
}

/// Adding a column after a linear objective leaves the objective with too few coefficients.
/// HiGHS accepts the model anyway, so `clone()` must not panic.
#[test]
fn objective_then_add_col_then_clone() {
    let mut model = model_with_extra_objective();
    model.add_col(0., 0..=1, []); // now 3 columns, but the cached objective has 2 coefficients
    let _ = model.clone();
}

/// HiGHS refuses a linear objective on a QP, so replaying the objective cache fails.
/// The original model only errors at solve time, so `clone()` must not panic.
#[test]
fn objective_then_hessian_then_clone() {
    let mut model = model_with_extra_objective();
    model.pass_hessian(HessianFormat::Triangular, [[(0, 1.)], [(1, 1.)]]); // turns it into a QP
    let _ = model.clone();
}
