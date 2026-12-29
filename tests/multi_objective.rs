use highs::{
    Col, ColProblem, HessianFormat, HighsModelStatus, HighsStatus, LinearObjective,
    LinearObjectiveError, Model, RowProblem, Sense,
};

fn objective(coefficients: &[f64], weight: f64, priority: i32) -> LinearObjective {
    let mut objective = LinearObjective::new(coefficients.to_vec());
    objective.weight = weight;
    objective.priority = priority as _;
    objective
}

#[track_caller]
fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} != {expected:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-6, "{actual:?} != {expected:?}");
    }
}

/// `costs` on x and y in [0, 10], with x + y <= 10
fn problem(costs: [f64; 2]) -> RowProblem {
    let mut pb = RowProblem::new();
    let x = pb.add_column(costs[0], 0..=10);
    let y = pb.add_column(costs[1], 0..=10);
    pb.add_row(..=10, [(x, 1.), (y, 1.)]);

    pb
}

/// Max x, then y, in lexicographic order
fn lexicographic(mut pb: RowProblem) -> Model {
    pb.add_linear_objective(objective(&[0., 1.], -1., 0));
    pb.add_linear_objective(objective(&[1., 0.], -1., 1));
    let mut model = pb.optimise(Sense::Minimise);
    model.set_option("blend_multi_objectives", false);

    model
}

#[test]
fn blend_uses_weights_and_offsets() {
    let mut pb = problem([0., 0.]);
    let mut max_x = objective(&[1., 0.], -1., 0);
    max_x.offset = 1.;
    let mut max_y = objective(&[0., 1.], -2., 0);
    max_y.offset = 3.;
    pb.add_linear_objective(max_x);
    pb.add_linear_objective(max_y);
    let solved = pb.optimise(Sense::Minimise).solve();
    assert_eq!(solved.status(), HighsModelStatus::Optimal);
    assert_close(solved.get_solution().columns(), &[0., 10.]);
    assert_close(&solved.linear_objective_values().unwrap(), &[1., 13.]);
    assert_close(&[solved.objective_value()], &[-27.]);
}

#[test]
fn lexicographic_follows_priorities() {
    let solved = lexicographic(problem([0., 0.])).solve();
    assert_eq!(solved.status(), HighsModelStatus::Optimal);
    assert_close(&solved.linear_objective_values().unwrap(), &[0., 10.]);
}

#[test]
fn lexicographic_tolerances() {
    for (abs, rel, x) in [
        (0., 0., 10.),
        (2., -1., 8.),
        (-1., 0.25, 5.),
        (2., 0.25, 8.),
        (-1., -1., 0.),
    ] {
        let mut model = problem([0., 0.]).optimise(Sense::Minimise);
        model.set_option("blend_multi_objectives", false);
        let mut max_x = objective(&[1., 0.], -1., 1);
        max_x.offset = 10.;
        max_x.abs_tolerance = abs;
        max_x.rel_tolerance = rel;
        model.add_linear_objective(max_x);
        model.add_linear_objective(objective(&[0., 1.], -1., 0));
        let solved = model.solve();
        assert_eq!(solved.status(), HighsModelStatus::Optimal);
        assert_close(solved.get_solution().columns(), &[x, 10. - x]);
    }
}

#[test]
fn lexicographic_mip() {
    let mut pb = ColProblem::new();
    let row = pb.add_row(..=3.5);
    pb.add_integer_column(0., 0..=10, [(row, 1.)]);
    pb.add_column(0., 0..=10, [(row, 1.)]);
    pb.add_linear_objective(objective(&[1., 0.], -1., 1));
    pb.add_linear_objective(objective(&[0., 1.], -1., 0));
    let mut model = pb.optimise(Sense::Minimise);
    model.set_option("blend_multi_objectives", false);
    let solved = model.solve();
    assert_eq!(solved.status(), HighsModelStatus::Optimal);
    assert_close(solved.get_solution().columns(), &[3., 0.5]);
}

#[test]
fn lexicographic_solution_has_only_the_model_rows() {
    const N: usize = 20;
    let mut pb = RowProblem::new();
    let cols: Vec<Col> = (0..N).map(|_| pb.add_column(0., 0..=1)).collect();
    pb.add_row(..=(N as f64), cols.iter().map(|&col| (col, 1.)));
    for i in 0..N {
        let mut coefficients = vec![0.; N];
        coefficients[i] = 1.;
        pb.add_linear_objective(objective(&coefficients, -1., i as i32));
    }

    let mut model = pb.optimise(Sense::Minimise);
    model.set_option("blend_multi_objectives", false);
    assert_eq!(model.solve_in_place(), HighsModelStatus::Optimal);
    assert_eq!(model.num_rows(), 1);

    let solution = model.get_solution();
    assert_close(solution.columns(), &[1.; N]);
    assert_close(solution.rows(), &[N as f64]);
    assert_eq!(solution.dual_rows().len(), 1);

    model.clear_linear_objectives();
    assert_eq!(model.get_solution().rows().len(), 1);

    model.solve_in_place();
    assert_eq!(model.get_solution().rows().len(), 1);
}

#[test]
fn clear_restores_the_base_objective() {
    for blend in [true, false] {
        let mut model = lexicographic(problem([1., 2.]));
        model.set_option("blend_multi_objectives", blend);
        model.set_sense(Sense::Maximise);
        model.solve_in_place();
        model.clear_linear_objectives();
        assert_eq!(model.linear_objective_values(), None);
        assert_eq!(model.solve_in_place(), HighsModelStatus::Optimal);
        assert_close(model.get_solution().columns(), &[0., 10.]);
        assert_close(&[model.objective_value()], &[20.]);
        assert_eq!(model.linear_objective_values(), Some(vec![]));
    }
}

#[test]
fn base_objective_changes_between_solves() {
    for blend in [true, false] {
        let mut model = lexicographic(problem([1., 2.]));
        model.set_option("blend_multi_objectives", blend);
        let mut model = Model::from(model.solve());
        let (x, y) = (Col::from(0), Col::from(1));
        assert_eq!(
            (model.get_column_cost(x), model.get_column_cost(y)),
            (1., 2.)
        );

        model.change_column_cost(x, 5.);
        let z = model.add_col(3., 0..=1, []);
        model.set_sense(Sense::Maximise);
        model.solve_in_place();
        assert_eq!(model.get_column_cost(x), 5.);
        assert_eq!(model.get_column_cost(z), 3.);

        let mut clone = model.clone();
        for model in [&mut model, &mut clone] {
            model.clear_linear_objectives();
            assert_eq!(model.solve_in_place(), HighsModelStatus::Optimal);
            assert_close(model.get_solution().columns(), &[10., 0., 1.]);
            assert_close(&[model.objective_value()], &[53.]);
        }
    }
}

#[test]
fn added_columns_have_zero_coefficients() {
    let mut pb = RowProblem::new();
    pb.add_column(0., 0..=1);
    pb.add_linear_objective(objective(&[1.], -1., 0));
    pb.add_column(0., 0..=1);
    let mut model = pb.optimise(Sense::Minimise);
    assert_eq!(model.solve_in_place(), HighsModelStatus::Optimal);
    assert_eq!(model.linear_objective_values(), Some(vec![1.]));

    model.add_col(0., 0..=1, []);
    model.add_columns([0..=1, 0..=1]);
    assert_eq!(model.linear_objective_values(), None);

    model.add_linear_objective(objective(&[0., 0., 0., 0., 1.], -1., 0));
    let mut clone = model.clone();
    for model in [&mut model, &mut clone] {
        assert_eq!(model.solve_in_place(), HighsModelStatus::Optimal);
        assert_eq!(model.linear_objective_values(), Some(vec![1., 1.]));
    }
}

#[test]
fn clone_preserves_lexicographic_objectives() {
    let mut model = lexicographic(problem([0., 0.]));
    let before_solve = model.clone();
    model.solve_in_place();
    for mut clone in [before_solve, model.clone(), model] {
        clone.set_option("blend_multi_objectives", false);
        assert_eq!(clone.solve_in_place(), HighsModelStatus::Optimal);
        assert_close(&clone.linear_objective_values().unwrap(), &[0., 10.]);
    }
}

#[test]
fn clone_preserves_hessian_and_objective() {
    // min x^2 - 4x, x = 2
    let mut pb = RowProblem::new();
    pb.add_column(0., 0..=10);
    pb.add_linear_objective(objective(&[1.], -4., 0));
    let mut model = pb.optimise(Sense::Minimise);
    model.pass_hessian(HessianFormat::Triangular, [[(0, 2.)]]);
    for model in [model.clone(), model] {
        let solved = model.solve();
        assert_eq!(solved.status(), HighsModelStatus::Optimal);
        let x = solved.get_solution().columns()[0];
        assert!((x - 2.).abs() < 1e-5, "x = {x}");
    }
}

#[test]
fn overwrite_replaces_objectives() {
    let mut model = lexicographic(problem([0., 0.]));
    model.solve_in_place();
    let mut pb = problem([1., 2.]);
    pb.add_linear_objective(objective(&[0., 1.], -1., 0));
    model.overwrite(pb);
    model.set_sense(Sense::Maximise);
    model.solve_in_place();
    assert_eq!(model.linear_objective_values(), Some(vec![10.]));
    assert_eq!(model.get_column_cost(Col::from(0)), 1.);

    let mut pb = problem([1., 2.]);
    pb.add_linear_objective(objective(&[0., 1.], -1., 0));
    pb.add_linear_objective(objective(&[1., 0.], -1., 0));
    assert_eq!(model.try_overwrite(pb), Err(HighsStatus::Error));
    assert_eq!((model.num_cols(), model.num_rows()), (0, 0));
}

#[test]
fn infeasible_has_no_values() {
    let mut model = lexicographic(problem([0., 0.]));
    model.add_row(11.., [(Col::from(0), 1.)]);
    let solved = model.solve();
    assert_eq!(solved.status(), HighsModelStatus::Infeasible);
    assert_eq!(solved.linear_objective_values(), None);
}

#[test]
fn invalid_objectives() {
    let mut pb = problem([0., 0.]);
    let wrong_count = LinearObjectiveError::WrongCoefficientCount {
        expected: 2,
        actual: 1,
    };
    let nan = LinearObjectiveError::NonFinite { field: "weight" };
    assert_eq!(
        pb.try_add_linear_objective(objective(&[1.], 1., 0)),
        Err(wrong_count)
    );

    let mut model = pb.optimise(Sense::Minimise);
    assert_eq!(
        model.try_add_linear_objective(objective(&[1.], 1., 0)),
        Err(wrong_count)
    );
    assert_eq!(
        model.try_add_linear_objective(objective(&[1., 1.], f64::NAN, 0)),
        Err(nan)
    );
}

#[test]
fn lexicographic_rejects_repeated_priorities_and_zero_weights() {
    let mut model = problem([0., 0.]).optimise(Sense::Minimise);
    model.set_option("blend_multi_objectives", false);
    model.add_linear_objective(objective(&[1., 0.], -1., 0));
    assert_eq!(
        model.try_add_linear_objective(objective(&[0., 1.], -1., 0)),
        Err(LinearObjectiveError::Highs(HighsStatus::Error))
    );

    model.add_linear_objective(objective(&[0., 1.], 0., 1));
    assert_eq!(model.try_solve_in_place(), Err(HighsStatus::Error));

    model.set_option("blend_multi_objectives", true);
    assert_eq!(model.try_solve_in_place(), Ok(HighsModelStatus::Optimal));
}
