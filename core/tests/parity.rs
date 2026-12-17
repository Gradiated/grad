//! Golden fields from the API planner on the same small synthetic datasets.
use grad_core::{plan, validate_record};
use serde_json::Value;

fn equivalent(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|other| equivalent(v, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(l, r)| equivalent(l, r))
        }
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => a == b,
    }
}

#[test]
fn api_plan_parity() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("plans.json")).unwrap();
    let mut failures = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let records = case["records"].as_array().unwrap();
        for r in records {
            validate_record(r).unwrap();
        }
        let actual = plan(&case["request"], records, 1).unwrap();
        for (k, v) in case["expected"].as_object().unwrap() {
            if !equivalent(v, &actual[k]) {
                failures.push(format!("case {i} field {k}: wanted {v}, got {}", actual[k]));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
