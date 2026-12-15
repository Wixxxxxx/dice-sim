//! The desktop command line: the window, bulk analysis and snapshots.
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, bail};
use dice_sim::DieSpec;
use dice_sim::lab::{Lab, Setup};
use dice_sim::roll::ThrowStyle;
use dice_sim::stats::{chi_squared, frequencies, p_value, p_value_one_fitted};
use dice_sim::theory::{bias_slope, bias_slope_error, quasi_static, symmetric_law};

const USAGE: &str = "\
Usage: dice-sim [COMMAND] [OPTIONS]

Commands:
  (none)            Open the window
  analyze           Roll in bulk and compare with theory
  snapshot FILE     Save a picture of the window as a PNG

Options:
  --load X          Exaggerate the centre-of-mass offset X times (default 1)
  --rolls N         Rolls per experiment (default 1000000; snapshot 200000)
  --at SECONDS      snapshot: catch the throw in mid-air instead of at rest
  --seed N          snapshot: which throw to show";

pub fn run() -> anyhow::Result<()> {
    let mut words = Vec::new();
    let mut setup = Setup::default();
    let (mut rolls, mut at, mut seed) = (None, None, 1);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--load" => setup.spec.load = value()?.parse()?,
            "--rolls" => rolls = Some(value()?.parse()?),
            "--at" => at = Some(value()?.parse()?),
            "--seed" => seed = value()?.parse()?,
            a if a.starts_with('-') => bail!("unknown option {a}\n\n{USAGE}"),
            _ => words.push(arg),
        }
    }
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words[..] {
        [] => crate::app::run(setup),
        ["analyze"] => {
            analyze(setup, rolls.unwrap_or(1_000_000));
            Ok(())
        }
        ["snapshot", file] => crate::app::snapshot(
            setup,
            rolls.unwrap_or(200_000),
            at,
            seed,
            &PathBuf::from(file),
        ),
        _ => bail!("{USAGE}"),
    }
}

fn analyze(setup: Setup, rolls: u64) {
    let undrilled = DieSpec {
        pip_depth: 0.0,
        ..setup.spec
    };
    experiment(
        "Undrilled die, hand throws (control: must be fair)",
        Setup {
            spec: undrilled,
            ..setup
        },
        rolls,
    );
    experiment(
        "Drilled die, gentle tip-over (the case theory solves exactly)",
        Setup {
            style: ThrowStyle::GENTLE,
            ..setup
        },
        rolls,
    );
    experiment("Drilled die, hand throws", setup, rolls);
}

fn experiment(title: &str, setup: Setup, rolls: u64) {
    let start = Instant::now();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut lab = Lab::start(setup, threads, rolls, false);
    lab.join();
    let (counts, die) = (lab.tally(), lab.die());
    let (seen, theory) = (frequencies(&counts), quasi_static(die));

    println!("\n{title}");
    println!(
        "  {} rolls in {:.0} s",
        crate::app::thousands(rolls),
        start.elapsed().as_secs_f64()
    );
    println!("  face   simulated      ± 1σ    quasi-static");
    for i in 0..6 {
        let sigma = (seen[i] * (1.0 - seen[i]) / rolls as f64).sqrt();
        println!(
            "     {}    {:.5}   {:.5}         {:.5}",
            i + 1,
            seen[i],
            sigma,
            theory[i]
        );
    }
    let fair = chi_squared(&counts, &[1.0 / 6.0; 6]);
    println!("  fair die             p = {:.2e}", p_value(fair));
    if setup.spec.pip_depth > 0.0 {
        let slope = bias_slope(die, &seen);
        let law = chi_squared(&counts, &symmetric_law(die, slope));
        println!(
            "  quasi-static theory  p = {:.2e}",
            p_value(chi_squared(&counts, &theory))
        );
        println!("  5:3:1 symmetry law   p = {:.2e}", p_value_one_fitted(law));
        println!(
            "  bias slope κ         {slope:.4} ± {:.4} simulated, {:.4} quasi-static",
            bias_slope_error(die, rolls),
            bias_slope(die, &theory)
        );
    }
}
