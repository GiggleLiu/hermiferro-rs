//! Solve min X11 + X22 subject to X12 = 1 and X PSD. The optimum is 2.
use hermiferro::CanonicalProblem;
use hermiferro::general::{GeneralSettings, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let problem = CanonicalProblem::from_json(include_str!("fixtures/trace-2x2.json"))?;
    let solution = solve(&problem, &GeneralSettings::default())?;
    if solution.status != "solved" {
        return Err(format!("solver returned {}", solution.status).into());
    }
    println!("status: {}", solution.status);
    println!(
        "objective: {:.9}",
        solution
            .internal_errors
            .as_ref()
            .expect("residuals")
            .primal_objective
    );
    println!("original variables: {:?}", solution.x);
    Ok(())
}
