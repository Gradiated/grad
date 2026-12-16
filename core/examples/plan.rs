//! Run the trainer parity cases through the same planner as the API and CLI.
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Cases {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    request: Value,
    records: Vec<Value>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input: Cases = serde_json::from_reader(std::io::stdin().lock())?;
    let plans = input
        .cases
        .iter()
        .map(|case| grad_core::plan(&case.request, &case.records, 1))
        .collect::<Result<Vec<_>, _>>()?;
    serde_json::to_writer(std::io::stdout().lock(), &plans)?;
    Ok(())
}
