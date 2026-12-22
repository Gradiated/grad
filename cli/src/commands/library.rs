//! Check out Git files without evaluating the project's Python code.
mod checkout;
use super::{envs::validate_slug, Ctx};
use crate::{
    cli::PapersCmd,
    output::{CliError, CliResult},
};
pub use checkout::{github, pull, Resource};

pub fn papers(ctx: &Ctx, cmd: PapersCmd) -> CliResult {
    match cmd {
        PapersCmd::Fork(a) => pull(ctx, Resource::Paper, a),
        PapersCmd::List(src) => checkout::list(ctx, src),
    }
}
