//! `screenshotfinder-solve [query.json]`
//!
//! Reads a query (see README) from the file or stdin and prints the result as
//! JSON. Used by the ScreenshotFinder app, but works on its own too.

use ssf_core::search::{run, Query};
use std::io::Read;

fn main() {
    let mut input = String::new();
    match std::env::args().nth(1) {
        Some(p) if p == "-h" || p == "--help" => {
            eprintln!("usage: screenshotfinder-solve [query.json]   (reads stdin without a file)");
            return;
        }
        Some(p) => input = std::fs::read_to_string(&p).unwrap_or_else(|e| die(&format!("{p}: {e}"))),
        None => {
            std::io::stdin().read_to_string(&mut input).unwrap_or_else(|e| die(&e.to_string()));
        }
    }
    let q: Query = serde_json::from_str(&input).unwrap_or_else(|e| die(&format!("bad query: {e}")));
    match run(&q) {
        Ok(o) => println!("{}", serde_json::to_string_pretty(&o).unwrap()),
        Err(e) => die(&e),
    }
}

fn die(msg: &str) -> ! {
    eprintln!("screenshotfinder-solve: {msg}");
    std::process::exit(1)
}
