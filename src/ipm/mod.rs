//! Native pure-Rust Homogeneous Self-Dual Interior-Point Method (HSD-IPM)
//! for linear-objective real and Hermitian semidefinite programs.
pub(crate) mod cones;
pub(crate) mod csc;
pub(crate) mod direct_kkt;
pub(crate) mod qdldl;
pub(crate) mod solver;

#[cfg(all(feature = "native-lapack", feature = "experimental-projection"))]
pub(crate) use cones::NativeHermitianEigenWorkspace;
pub(crate) use cones::{CompositeCone, ConeBlock, HermitianEigenChecker, soc_violation};
pub use cones::{ConeSpec, RealPsdCone, SecondOrderCone};
pub use csc::CscMatrix;
pub use solver::{CandidateCheck, IpmSettings, IpmSolution, IpmSolver, IpmStatus};
pub(crate) use solver::{KktSolver, LinearSolverInfo, ProblemData};
