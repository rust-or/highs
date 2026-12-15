# highs

[![highs docs badge](https://docs.rs/highs/badge.svg)](https://docs.rs/highs)

Safe rust bindings to the Highs MILP Solver. Best used from the [**good_lp**](https://crates.io/crates/good_lp) linear
programming modeler.

## Usage examples

#### Building a problem variable by variable

```rust
use highs::{ColProblem, Sense};

fn main() {
    let mut pb = ColProblem::new();
    // We cannot use more then 5 units of sugar in total.
    let sugar = pb.add_row(..=5);
    // We cannot use more then 3 units of milk in total.
    let milk = pb.add_row(..=3);
    // We have a first cake that we can sell for 2€. Baking it requires 1 unit of milk and 2 of sugar.
    pb.add_integer_column(2., 0.., &[(sugar, 2.), (milk, 1.)]);
    // We have a second cake that we can sell for 8€. Baking it requires 2 units of milk and 3 of sugar.
    pb.add_integer_column(8., 0.., &[(sugar, 3.), (milk, 2.)]);
    // Find the maximal possible profit
    let solution = pb.optimise(Sense::Maximise).solve().get_solution();
    // The solution is to bake one cake of each sort
    assert_eq!(solution.columns(), vec![1., 1.]);
}
```

#### Building a problem constraint by constraint

```rust
use highs::*;

fn main() {
    let mut pb = RowProblem::new();
    // Optimize 3x - 2y with x<=6 and y>=5
    let x = pb.add_column(3., ..6);
    let y = pb.add_column(-2., 5..);
    pb.add_row(2.., &[(x, 3.), (y, 8.)]); // 2 <= x*3 + y*8
}
```

## HiPO interior-point solver

The `hipo` feature builds HiGHS with HiPO, its interior-point solver:

```toml
highs = { version = "2", features = ["hipo"] }
```

To use HiPO, set the `solver` option to `"hipo"`. To use HiPO in the MIP solver, set `mip_ipm_solver` or `mip_lp_solver` to `"hipo"`.

With this feature, `"ipm"` also uses HiPO, in every crate of the build: Cargo enables a feature for the whole dependency graph. To keep the previous interior-point solver, set `"ipx"`.

HiPO needs a BLAS library. On Apple targets, HiGHS uses Accelerate. On other targets, the build downloads OpenBLAS and links it statically, so it needs `git` and network access. For platform limits, see the [highs-sys README](https://github.com/rust-or/highs-sys#hipo-interior-point-solver).

### Licensing

This crate is MIT OR Apache-2.0. The license terms of the HiGHS code compiled into your binary depend on the `hipo` feature:

- Without `hipo` (the default), all compiled-in code is under permissive licenses: HiGHS and cuPDLP-C are MIT, and pdqsort is zlib.
- With `hipo`, the binary also contains METIS and QDLDL (Apache-2.0), AMD (BSD-3-Clause), RCM (MIT) and, except on Apple targets, OpenBLAS (BSD-3-Clause). If you distribute such a binary, you must meet the Apache-2.0 and BSD-3-Clause conditions, such as including the license texts and attribution notices.

For the full list and the license texts, see [`THIRD_PARTY_NOTICES.md`](https://github.com/ERGO-Code/HiGHS/blob/v1.16.1/THIRD_PARTY_NOTICES.md) in HiGHS.
