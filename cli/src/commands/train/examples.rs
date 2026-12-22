use std::collections::BTreeSet;

use grad_sdk::{
    Client, ExamplesFilter, ListParams, RunExample, RunExamplesPage, LIST_RUN_EXAMPLES_LIMIT_MAX,
};

use crate::cli::{PageArgs, RunExamplesArgs};
use crate::commands::{more_hint, page, resolve_run};
use crate::output::{num, opt, pct, CliError, CliResult, Out};

const DEFAULT_PAGE_SIZE: usize = 50;
const PREVIEW_CHARS: usize = 56;

pub(super) async fn show(c: &Client, out: &Out, args: RunExamplesArgs) -> CliResult {
    if args
        .page
        .limit
        .is_some_and(|n| !(1..=LIST_RUN_EXAMPLES_LIMIT_MAX).contains(&n))
    {
        return Err(CliError::usage(format!(
            "--limit must be between 1 and {LIST_RUN_EXAMPLES_LIMIT_MAX}"
        )));
    }
    let run_id = if args.run.starts_with("run_") {
        args.run
    } else {
        resolve_run(c, out, &args.run).await?.id
    };
    let filter = ExamplesFilter {
        search: args.search,
        filter: args.filter.filter(|s| s != "all"),
        pick: args.pick,
        question: args.question,
        class: args.class,
    };

    let result = if args.fold.is_some() || args.id.is_some() {
        // The API caps stored examples at this page size. Fetch them only when
        // the user requests a selector the server doesn't provide.
        let all = c
            .runs()
            .examples_page(
                &run_id,
                &filter,
                &ListParams {
                    limit: Some(LIST_RUN_EXAMPLES_LIMIT_MAX),
                    cursor: None,
                },
            )
            .await?;
        if all.next_cursor.is_some() {
            return Err(CliError::general(
                "examples_page_limit",
                "the server returned more pages than the supported run examples limit",
            ));
        }
        select(all, args.fold.as_deref(), args.id.as_deref(), &args.page)?
    } else {
        c.runs()
            .examples_page(&run_id, &filter, &page(&args.page))
            .await?
    };

    more_hint(
        out,
        "/v1/runs/{id}/examples",
        &args.page,
        result.data.len(),
        result.next_cursor.as_deref(),
    )?;
    if !out.json {
        print(out, &result, args.id.is_some(), filter.question.as_deref());
    }
    out.done(&result)
}

fn select(
    mut result: RunExamplesPage,
    fold: Option<&str>,
    id: Option<&str>,
    page: &PageArgs,
) -> CliResult<RunExamplesPage> {
    if let Some(id) = id {
        result.data = result
            .data
            .into_iter()
            .find(|e| e.id == id)
            .into_iter()
            .collect();
    }
    if let Some(fold) = fold {
        result.data.retain(|e| e.fold.as_str() == fold);
    }
    result.total = result.data.len() as i64;

    let prefix = format!("fold:{}:", fold.unwrap_or_default());
    let start = match &page.cursor {
        None => 0,
        Some(cursor) => cursor
            .strip_prefix(&prefix)
            .and_then(|offset| offset.parse::<usize>().ok())
            .ok_or_else(|| CliError::usage("--cursor must come from a page for the same --fold"))?,
    };
    let limit = page.limit.map_or(DEFAULT_PAGE_SIZE, |n| n as usize);
    result.data = result.data.into_iter().skip(start).take(limit).collect();
    let end = start + result.data.len();
    result.next_cursor = (end < result.total as usize).then(|| format!("{prefix}{end}"));
    Ok(result)
}

fn print(out: &Out, page: &RunExamplesPage, detail: bool, question: Option<&str>) {
    if !page.available {
        out.line("This run has no recorded held-out examples.");
    } else if page.total == 0 {
        out.line("No matching examples.");
    } else if page.data.is_empty() {
        out.line(format!(
            "No examples on this page ({} matches).",
            page.total
        ));
    } else if detail {
        print_detail(out, &page.data[0]);
    } else {
        out.line(format!(
            "Showing {} of {} matching examples",
            page.data.len(),
            page.total
        ));
        out.table(
            &["id", "fold", "prediction", "verdict", "prompt or state"],
            page.data.iter().map(|e| row(e, question)).collect(),
        );
        out.line(format!(
            "Inspect one prediction with grad runs examples {} --id EXAMPLE_ID",
            page.run_id
        ));
    }
}

fn row(example: &RunExample, question: Option<&str>) -> Vec<String> {
    let (prediction, verdict) = if let Some(router) = &example.router {
        let verdict = match router.quality_kept {
            Some(true) => "quality kept",
            Some(false) => "quality lost",
            None => "unscored",
        };
        let prediction = match &router.oracle {
            Some(oracle) if *oracle != router.pick => {
                format!("{} (oracle {})", router.pick, oracle)
            }
            _ => router.pick.clone(),
        };
        (prediction, verdict.to_string())
    } else if let Some(decision) = &example.decision {
        let answers: Vec<_> = decision
            .answers
            .iter()
            .filter(|(name, _)| question.is_none_or(|q| *name == q))
            .map(|(_, answer)| answer)
            .collect();
        let correct = answers.iter().filter(|answer| answer.correct).count();
        let confidence = answers
            .iter()
            .map(|answer| answer.confidence)
            .reduce(f64::min)
            .map(|p| format!("{} min confidence", pct(p)))
            .unwrap_or_else(|| "-".into());
        (format!("{correct}/{} correct", answers.len()), confidence)
    } else if let Some(e) = example
        .embedding
        .as_ref()
        .filter(|e| e.rank > 0 && e.baseline_rank > 0)
    {
        let verdict = match e.rank.cmp(&e.baseline_rank) {
            std::cmp::Ordering::Less => "improved",
            std::cmp::Ordering::Equal => "unchanged",
            std::cmp::Ordering::Greater => "regressed",
        };
        (
            format!("rank {} -> {}", e.baseline_rank, e.rank),
            verdict.into(),
        )
    } else {
        ("-".into(), "-".into())
    };
    let text = example
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .or_else(|| example.messages.last())
        .map(|m| m.content.as_str())
        .filter(|s| !s.is_empty())
        .or(example.record_id.as_deref())
        .unwrap_or("-");
    let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single_line.chars().filter(|ch| !ch.is_control());
    let mut preview: String = chars.by_ref().take(PREVIEW_CHARS).collect();
    if chars.next().is_some() {
        preview.push('…');
    }
    vec![
        example.id.clone(),
        example.fold.to_string(),
        prediction,
        verdict,
        preview,
    ]
}

fn print_detail(out: &Out, example: &RunExample) {
    out.kv(&[
        ("Example", example.id.clone()),
        ("Fold", example.fold.to_string()),
        ("Record", opt(&example.record_id)),
        ("Session", opt(&example.session_id)),
        ("Truncated", opt(&example.truncated)),
    ]);
    if let Some(e) = &example.embedding {
        let rank = |n: i64| if n > 0 { n.to_string() } else { "-".into() };
        let document = |text: &str| text.chars().filter(|c| !c.is_control()).collect::<String>();
        out.kv(&[
            ("Baseline rank", rank(e.baseline_rank)),
            (
                "Baseline best relevant document",
                document(e.baseline_positive.as_deref().unwrap_or("-")),
            ),
            ("Trained rank", rank(e.rank)),
            ("Trained best relevant document", document(&e.positive)),
        ]);
    }
    if let Some(router) = &example.router {
        out.kv(&[
            ("Pick", router.pick.clone()),
            ("Oracle", opt(&router.oracle)),
            ("Quality kept", opt(&router.quality_kept)),
            ("Cheaper", opt(&router.cheaper)),
        ]);
        let models: BTreeSet<_> = router
            .scores
            .keys()
            .chain(router.probabilities.keys())
            .collect();
        out.table(
            &["candidate", "label score", "predicted success"],
            models
                .into_iter()
                .map(|model| {
                    vec![
                        model.clone(),
                        router
                            .scores
                            .get(model)
                            .map_or_else(|| "-".into(), |v| num(*v)),
                        router
                            .probabilities
                            .get(model)
                            .map_or_else(|| "-".into(), |v| pct(*v)),
                    ]
                })
                .collect(),
        );
    }
    if let Some(decision) = &example.decision {
        out.table(
            &[
                "question",
                "label",
                "predicted",
                "correct",
                "confidence",
                "probabilities",
            ],
            decision
                .answers
                .iter()
                .map(|(question, answer)| {
                    vec![
                        question.clone(),
                        answer.gold.to_string(),
                        answer.predicted.to_string(),
                        answer.correct.to_string(),
                        pct(answer.confidence),
                        answer
                            .probabilities
                            .iter()
                            .map(|(label, p)| format!("{label} {}", pct(*p)))
                            .collect::<Vec<_>>()
                            .join(", "),
                    ]
                })
                .collect(),
        );
    }
    if example.truncated == Some(true) {
        out.line("Messages were shortened or omitted in the report. See the dataset for the full record.");
    }
    for msg in &example.messages {
        let role: String = msg.role.chars().filter(|ch| !ch.is_control()).collect();
        let content: String = msg
            .content
            .chars()
            .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
            .collect();
        out.line(format!("\n[{role}]\n{content}"));
    }
}

#[test]
fn embedding_rank_change() {
    let mut example: RunExample = serde_json::from_value(serde_json::json!({
        "embedding": {"rank": 2, "baseline_rank": 5}
    }))
    .unwrap();
    assert_eq!(row(&example, None)[2..4], ["rank 5 -> 2", "improved"]);
    example.embedding.as_mut().unwrap().rank = 0;
    assert_eq!(row(&example, None)[2..4], ["-", "-"]);
}
