#[path = "support/worker.rs"]
mod worker;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    worker::serve(hermiferro::projection::solve, 2048, false)
}
