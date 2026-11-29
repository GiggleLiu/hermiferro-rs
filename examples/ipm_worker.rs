#[path = "support/worker.rs"]
mod worker;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    worker::serve(hermiferro::general::solve, 80, true)
}
