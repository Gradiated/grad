//! Live: a TrainerSession through a real grad-server and the torch trainer worker on the tiny
//! CPU Qwen3 (grad-test-stack --worker torch). Skips without
//! `grad-test-stack`, with `GRAD_SKIP_LIVE=1`, or without
//! `GRAD_TRAINER_PYTHON` (a Python with torch, transformers and peft).

use grad::*;
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

struct Stack {
    child: Child,
    info: Value,
}

impl Drop for Stack {
    fn drop(&mut self) {
        // wait() closes the child's stdin, which triggers the stack's cleanup.
        let _ = self.child.wait();
    }
}

fn start_torch_stack() -> Option<Stack> {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let harness = std::env::var_os("GRAD_TEST_STACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let target = std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into());
            repo.join(target).join("debug/grad-test-stack")
        });
    if !harness.exists() && std::env::var_os("GRAD_TEST_STACK").is_none() {
        eprintln!("skipping live test: {} not built", harness.display());
        return None;
    }
    let python = std::env::var("GRAD_TRAINER_PYTHON").ok().filter(|py| {
        Command::new(py)
            .args(["-c", "import torch, transformers, peft"])
            .status()
            .is_ok_and(|s| s.success())
    });
    if std::env::var("GRAD_SKIP_LIVE").as_deref() == Ok("1") || python.is_none() {
        eprintln!(
            "skipping the trainer live test: needs live tests enabled and GRAD_TRAINER_PYTHON"
        );
        return None;
    }
    let mut child = Command::new(harness)
        .args(["--worker", "torch", "--auth", "api_key"])
        .current_dir(repo)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start harness");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let _ = BufReader::new(stdout).read_line(&mut line);
        let _ = tx.send(line);
    });
    let line = rx
        .recv_timeout(Duration::from_secs(600))
        .expect("harness did not report ready");
    let info = serde_json::from_str(line.trim())
        .unwrap_or_else(|e| panic!("invalid harness response: {e}"));
    Some(Stack { child, info })
}

#[tokio::test(flavor = "multi_thread")]
async fn live_trainer_on_the_torch_worker() {
    let Some(stack) = start_torch_stack() else {
        return;
    };
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(stack.info["base_url"].as_str().unwrap())
        .api_key(stack.info["api_key"].as_str().unwrap())
        .build()
        .unwrap();
    let opts = TrainerOptions {
        lora: Some((8, 16)),
        ..TrainerOptions::new(1.0)
    };
    let mut s = c.trainers().create("test/tiny-qwen3", &opts).await.unwrap();
    let chats: Vec<Datum> = (0..4)
        .map(|i| {
            Datum::chat(vec![
                ChatMessage::user(format!("What is {i} plus {i}?")),
                ChatMessage::assistant(format!("It is {}.", 2 * i)),
            ])
        })
        .collect();
    let prompt = Prompt::chat(chats[0].messages.clone().unwrap()[..1].to_vec());

    // Queued before the worker has loaded the model.
    let fb = s.forward_backward(&chats, Loss::default()).await.unwrap();
    let step = s.optim_step(AdamW::new(1e-3)).await.unwrap();
    let sampled = s
        .sample(
            &[prompt],
            &SampleOptions {
                num_samples: 2,
                seed: Some(1),
                ..SampleOptions::new(4)
            },
        )
        .await
        .unwrap();

    let loss = fb.result().await.unwrap();
    assert!(
        loss.loss > 0.0 && loss.metrics.trained_tokens > 0,
        "{loss:?}"
    );
    let st = step.result().await.unwrap();
    assert_eq!((st.step, st.skipped), (1, false));
    let group = sampled.result().await.unwrap().remove(0);
    assert_eq!(group.samples.len(), 2);
    let sample = &group.samples[0];
    assert!(!sample.tokens.is_empty() && sample.tokens.len() <= 4);
    assert_eq!(sample.logprobs.len(), sample.tokens.len());

    // The sample trains exactly as generated.
    let datum = Datum::from_sample(&group.prompt_tokens, sample);
    let scored = s
        .forward(std::slice::from_ref(&datum), "current")
        .await
        .unwrap();
    let trained = s
        .forward_backward(std::slice::from_ref(&datum), Loss::default())
        .await
        .unwrap();
    let lp = scored.result().await.unwrap().logprobs.remove(0);
    assert_eq!(
        (lp.len(), lp[0]),
        (datum.tokens.as_ref().unwrap().len(), 0.0)
    );
    assert_eq!(
        trained.result().await.unwrap().weight_sum,
        sample.tokens.len() as f64
    );

    // A bad datum is refused (or fails its op); the trainer keeps going.
    let bad = s
        .forward_backward(
            &[Datum::tokens(vec![1, 2]).weights(vec![1.0, 1.0])],
            Loss::default(),
        )
        .await;
    let code = match bad {
        Err(e) => e.code(),
        Ok(f) => f.result().await.err().unwrap().code(),
    };
    assert_eq!(code, "invalid_datum");

    let saved = s
        .save_state(Some("rust-live"))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(saved.checkpoint.step, 1);
    let exported = s
        .export(Some("rust-live-lora"))
        .await
        .unwrap()
        .result()
        .await
        .unwrap();
    assert_eq!(
        (
            exported.artifact.name.as_str(),
            exported.artifact.format.as_str()
        ),
        ("rust-live-lora", "peft_lora")
    );
    let t = s.refresh().await.unwrap();
    assert_eq!(t.step, 1);
    assert!(t.usage.tokens > 0);
    s.close(false).await.unwrap();
    let late = s.optim_step(AdamW::new(1e-3)).await;
    let code = match late {
        Err(e) => e.code(),
        Ok(f) => f.result().await.err().unwrap().code(),
    };
    assert_eq!(code, "trainer_closed");
}
