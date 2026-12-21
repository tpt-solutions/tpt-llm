//! `tpt-llm report <metrics.csv> --out run.html`: one static HTML page for a training run.
//!
//! The page is self-contained (inline SVG, no scripts, no network), so it can be opened
//! offline or attached to a run's record.

use std::fmt::Write as _;
use std::path::Path;

use crate::{flag_str, ok, split_flags, usage_error, CliResult};

/// One metrics row. Missing values (no validation this step) are `None`.
#[derive(Debug, PartialEq)]
struct Row {
    step: f64,
    train: Option<f64>,
    val: Option<f64>,
    grad: Option<f64>,
    rollback: bool,
}

/// Parses the CSV written by `train --metrics`. Columns are found by name, so files from
/// before the `event` column still load.
fn parse(text: &str) -> Result<Vec<Row>, String> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .ok_or("the metrics file is empty")?
        .split(',')
        .collect();
    let col = |name: &str| header.iter().position(|h| *h == name);
    let step_col = col("step").ok_or("the metrics file has no step column")?;
    let train_col = col("train_loss").ok_or("the metrics file has no train_loss column")?;
    let val_col = col("val_loss");
    let grad_col = col("grad_norm");
    let event_col = col("event");

    let mut rows = Vec::new();
    for (n, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        let num = |c: Option<usize>| -> Result<Option<f64>, String> {
            match c.and_then(|c| fields.get(c)).map(|s| s.trim()) {
                None | Some("") => Ok(None),
                Some(s) => s
                    .parse::<f64>()
                    .map(Some)
                    .map_err(|_| format!("line {}: not a number: {s}", n + 2)),
            }
        };
        let step = num(Some(step_col))?.ok_or_else(|| format!("line {}: no step", n + 2))?;
        rows.push(Row {
            step,
            train: num(Some(train_col))?,
            val: num(val_col)?,
            grad: num(grad_col)?,
            rollback: event_col
                .and_then(|c| fields.get(c))
                .is_some_and(|e| e.trim() == "rollback"),
        });
    }
    Ok(rows)
}

/// Escapes text for an HTML element.
fn esc(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// A named, coloured series of (x, y) points.
type Series<'a> = (&'a str, &'a str, Vec<(f64, f64)>);

/// One line chart as inline SVG. `marks` are x positions drawn as red ticks (rollbacks).
fn chart(title: &str, series: &[Series<'_>], marks: &[f64]) -> String {
    const W: f64 = 760.0;
    const H: f64 = 240.0;
    const PAD: f64 = 48.0;
    let points = || series.iter().flat_map(|(_, _, p)| p.iter());
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in points() {
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    if !x0.is_finite() {
        return format!("<h2>{}</h2><p>no data</p>", esc(title));
    }
    if x1 <= x0 {
        x1 = x0 + 1.0;
    }
    if y1 <= y0 {
        y1 = y0 + 1.0;
    }
    let sx = |x: f64| PAD + (x - x0) / (x1 - x0) * (W - 2.0 * PAD);
    let sy = |y: f64| H - PAD - (y - y0) / (y1 - y0) * (H - 2.0 * PAD);

    let mut svg = format!(
        r#"<h2>{}</h2><svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{}">"#,
        esc(title),
        esc(title)
    );
    let _ = write!(
        svg,
        r##"<rect x="{PAD}" y="{PAD}" width="{}" height="{}" fill="none" stroke="#999"/>"##,
        W - 2.0 * PAD,
        H - 2.0 * PAD
    );
    let _ = write!(
        svg,
        r##"<text x="4" y="{}" font-size="11">{y1:.4}</text><text x="4" y="{}" font-size="11">{y0:.4}</text>"##,
        PAD + 4.0,
        H - PAD
    );
    let _ = write!(
        svg,
        r##"<text x="{PAD}" y="{}" font-size="11">step {x0}</text><text x="{}" y="{}" font-size="11" text-anchor="end">step {x1}</text>"##,
        H - PAD + 16.0,
        W - PAD,
        H - PAD + 16.0
    );
    for &m in marks {
        let x = sx(m);
        let _ = write!(
            svg,
            r##"<line x1="{x:.1}" y1="{PAD}" x2="{x:.1}" y2="{}" stroke="#c00" stroke-dasharray="3 3"/>"##,
            H - PAD
        );
    }
    for (name, color, pts) in series {
        if pts.is_empty() {
            continue;
        }
        let coords: Vec<String> = pts
            .iter()
            .map(|&(x, y)| format!("{:.1},{:.1}", sx(x), sy(y)))
            .collect();
        let _ = write!(
            svg,
            r#"<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{}"><title>{}</title></polyline>"#,
            coords.join(" "),
            esc(name)
        );
    }
    svg.push_str("</svg>");
    svg
}

/// Renders the whole page.
fn render(source: &str, rows: &[Row]) -> String {
    let series_of = |f: fn(&Row) -> Option<f64>| -> Vec<(f64, f64)> {
        rows.iter()
            .filter_map(|r| f(r).map(|y| (r.step, y)))
            .collect()
    };
    let train = series_of(|r| r.train);
    let val = series_of(|r| r.val);
    let grad = series_of(|r| r.grad);
    let rollbacks: Vec<f64> = rows.iter().filter(|r| r.rollback).map(|r| r.step).collect();

    let first = train.first().map(|p| p.1);
    let last = train.last().map(|p| p.1);
    let best_val = val
        .iter()
        .map(|p| p.1)
        .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.min(v))));
    let peak_grad = grad
        .iter()
        .map(|p| p.1)
        .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))));
    let fmt = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.4}"));

    let mut html = String::new();
    let _ = write!(
        html,
        r#"<!doctype html><html lang="en"><head><meta charset="utf-8"><title>tpt-llm run: {src}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse}}td,th{{padding:4px 12px;border-bottom:1px solid #ddd;text-align:left}}
svg{{max-width:100%;height:auto}}</style></head><body>
<h1>Training run: {src}</h1>
<table>
<tr><th>steps logged</th><td>{steps}</td></tr>
<tr><th>train loss, first → last</th><td>{first} → {last}</td></tr>
<tr><th>best validation loss</th><td>{best_val}</td></tr>
<tr><th>peak gradient norm</th><td>{peak_grad}</td></tr>
<tr><th>rollbacks</th><td>{rb}</td></tr>
</table>
"#,
        src = esc(source),
        steps = rows.len(),
        first = fmt(first),
        last = fmt(last),
        best_val = fmt(best_val),
        peak_grad = fmt(peak_grad),
        rb = rollbacks.len(),
    );
    html.push_str(&chart(
        "Training loss",
        &[
            ("train loss", "#1f6feb", train),
            ("validation loss", "#2da44e", val),
        ],
        &rollbacks,
    ));
    html.push_str(&chart(
        "Gradient norm",
        &[("grad norm", "#8250df", grad)],
        &[],
    ));
    html.push_str(
        "<p>Red dashed lines mark rollbacks: a divergent step was undone and the learning rate halved.</p></body></html>\n",
    );
    html
}

/// `tpt-llm report <metrics.csv> --out run.html`.
pub fn report(args: &[String]) -> CliResult {
    let (pos, kv, _) = match split_flags(args, &["--out"], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [csv] = pos[..] else {
        return usage_error("report needs <metrics.csv>");
    };
    let Some(out) = flag_str(&kv, "--out") else {
        return usage_error("report needs --out <run.html>");
    };
    let text = std::fs::read_to_string(csv)?;
    let rows = match parse(&text) {
        Ok(r) if !r.is_empty() => r,
        Ok(_) => return usage_error("the metrics file has no steps"),
        Err(e) => return usage_error(&e),
    };
    let name = Path::new(csv)
        .file_name()
        .map_or(csv.to_string(), |n| n.to_string_lossy().into_owned());
    std::fs::write(out, render(&name, &rows))?;
    let rollbacks = rows.iter().filter(|r| r.rollback).count();
    ok(format!(
        "wrote {out}: {} steps, {rollbacks} rollbacks\n",
        rows.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events_and_empty_validation() {
        let text = "step,train_loss,val_loss,lr,grad_norm,event\n1,2.5,,0.01,0.3,\n2,2.4,2.6,0.01,0.2,\n3,9.0,,0.01,0.9,rollback\n";
        let rows = parse(text).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].val, None);
        assert_eq!(rows[1].val, Some(2.6));
        assert!(rows[2].rollback);
    }

    #[test]
    fn older_files_without_an_event_column_load() {
        let rows = parse("step,train_loss,val_loss,lr,grad_norm\n1,2.5,,0.01,0.3\n").unwrap();
        assert_eq!(rows.len(), 1);
        assert!(!rows[0].rollback);
    }

    #[test]
    fn rejects_a_file_without_a_loss_column() {
        assert!(parse("step,lr\n1,0.1\n").is_err());
    }

    #[test]
    fn page_marks_rollbacks_and_is_self_contained() {
        let rows = parse("step,train_loss,val_loss,lr,grad_norm,event\n1,2.5,,0.01,0.3,\n2,9.0,,0.01,0.9,rollback\n").unwrap();
        let html = render("run.csv", &rows);
        assert!(html.contains("<polyline"));
        assert!(html.contains("stroke=\"#c00\""));
        assert!(!html.contains("<script"));
    }
}
