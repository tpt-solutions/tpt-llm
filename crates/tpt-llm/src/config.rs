//! `--config FILE.toml`: run options from a file. Each key is a flag without its leading
//! dashes (`val_frac = 0.2` means `--val-frac 0.2`). `shard` names the input. Flags given
//! on the command line come after the file's values, so they override them.

/// Number of positional (non-flag) arguments, counting the same way as the flag parser.
fn split_positional_count(args: &[String], valued: &[&str], bare: &[&str]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if valued.contains(&a) {
            i += 2;
        } else if bare.contains(&a) || a.starts_with("--") {
            i += 1;
        } else {
            count += 1;
            i += 1;
        }
    }
    count
}

/// Replaces `--config FILE` with the flags the file describes. Returns `args` unchanged
/// when there is no `--config`.
pub fn expand(args: &[String], valued: &[&str], bare: &[&str]) -> Result<Vec<String>, String> {
    let Some(i) = args
        .iter()
        .position(|a| a == "--config" || a.starts_with("--config="))
    else {
        return Ok(args.to_vec());
    };
    // `--config FILE` takes the next argument; `--config=FILE` carries it.
    let (path, consumed) = match args[i].strip_prefix("--config=") {
        Some(p) => (p.to_string(), 1),
        None => (args.get(i + 1).ok_or("--config needs a file")?.clone(), 2),
    };
    let mut rest = args.to_vec();
    rest.drain(i..i + consumed);

    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let table: toml::Table = text.parse().map_err(|e| format!("{path}: {e}"))?;
    let cli_has_shard = split_positional_count(&rest, valued, bare) > 0;

    let mut out = Vec::new();
    for (key, value) in table.iter() {
        if key == "shard" {
            if !cli_has_shard {
                let s = value
                    .as_str()
                    .ok_or_else(|| format!("{path}: shard must be a string"))?;
                out.push(s.to_string());
            }
            continue;
        }
        let flag = format!("--{}", key.replace('_', "-"));
        match value {
            toml::Value::Boolean(true) => out.push(flag),
            toml::Value::Boolean(false) => {}
            toml::Value::String(s) => {
                out.push(flag);
                out.push(s.clone());
            }
            toml::Value::Integer(n) => {
                out.push(flag);
                out.push(n.to_string());
            }
            toml::Value::Float(f) => {
                out.push(flag);
                out.push(f.to_string());
            }
            _ => return Err(format!("{path}: {key} must be a string, number or boolean")),
        }
    }
    out.extend(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_file_and_keeps_cli_overrides_last() {
        let path = std::env::temp_dir().join(format!("tpt-llm-config-{}.toml", std::process::id()));
        std::fs::write(
            &path,
            "shard = \"a.tpts\"\narch = \"mamba\"\nval_frac = 0.2\ngpu = false\nstate = 8\n",
        )
        .unwrap();
        let args: Vec<String> = ["--config", path.to_str().unwrap(), "--steps", "5"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let out = expand(
            &args,
            &["--arch", "--val-frac", "--state", "--steps"],
            &["--gpu"],
        )
        .unwrap();
        assert!(out.contains(&"a.tpts".to_string()));
        assert!(out.windows(2).any(|w| w == ["--val-frac", "0.2"]));
        assert!(!out.contains(&"--gpu".to_string()));
        assert!(!out.contains(&"--config".to_string()));
        assert_eq!(out.last().unwrap(), "5");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn cli_shard_wins_over_file_shard() {
        let path =
            std::env::temp_dir().join(format!("tpt-llm-config2-{}.toml", std::process::id()));
        std::fs::write(&path, "shard = \"file.tpts\"\n").unwrap();
        let args: Vec<String> = ["cli.tpts", "--config", path.to_str().unwrap()]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let out = expand(&args, &[], &[]).unwrap();
        assert!(out.contains(&"cli.tpts".to_string()));
        assert!(!out.contains(&"file.tpts".to_string()));
        let _ = std::fs::remove_file(path);
    }
}
