use irt_core::NA;
use std::{
    error::Error,
    fs::File,
    io::{BufReader, Read},
};
type Output<T> = std::result::Result<T, Box<dyn Error>>;

fn category(v: &str) -> Output<u8> {
    if let [v @ b'0'..=b'9'] = v.as_bytes() {
        return Ok(v - b'0');
    }
    let s = v.trim();
    if ["", ".", "NA", "NaN", "null", "N/A"]
        .iter()
        .any(|x| s.eq_ignore_ascii_case(x))
    {
        return Ok(NA);
    }
    let n = s.parse::<f64>()?;
    if !(0.0..32.).contains(&n) || n.fract() != 0. {
        return Err(format!("invalid response {s:?}").into());
    }
    Ok(n as u8)
}

// Strict single-digit CSV subset. Any other syntax goes to the CSV reader.
fn digits(bytes: &[u8], width: usize, columns: Option<&str>) -> Option<Vec<u8>> {
    let data = if let Some(names) = columns {
        let mut used = std::collections::HashSet::new();
        if names.contains(['"', '\r', '\n'])
            || !names
                .split(',')
                .all(|s| !s.is_empty() && s == s.trim() && used.insert(s))
            || used.len() != width
        {
            return None;
        }
        bytes.strip_prefix(names.as_bytes())?.strip_prefix(b"\n")?
    } else {
        bytes
    };
    let stride = width.checked_mul(2)?;
    if stride == 0 || data.is_empty() || !data.len().is_multiple_of(stride) {
        return None;
    }
    let mut result = vec![0; data.len() / 2];
    for (row, out) in data
        .chunks_exact(stride)
        .zip(result.chunks_exact_mut(width))
    {
        for (j, (v, pair)) in out.iter_mut().zip(row.as_chunks::<2>().0).enumerate() {
            let sep = if j + 1 == width { b'\n' } else { b',' };
            if pair[1] != sep || !pair[0].is_ascii_digit() {
                return None;
            }
            *v = pair[0] - b'0';
        }
    }
    Some(result)
}

pub fn responses(path: &str, width: usize, columns: Option<&str>) -> Output<Vec<u8>> {
    let file = File::open(path)?;
    if path.ends_with(".csv")
        && file.metadata()?.len() <= 32 * 1024 * 1024
        && let Some(x) = digits(&std::fs::read(path)?, width, columns)
    {
        return Ok(x);
    }
    let file = BufReader::new(file);
    let input: Box<dyn Read> = if path.ends_with(".gz") {
        Box::new(flate2::read::MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut out = Vec::new();
    if path.trim_end_matches(".gz").ends_with(".json") {
        if columns.is_some() {
            return Err("JSON expects an array of rows in bank order".into());
        }
        let rows: Vec<Vec<serde_json::Value>> = serde_json::from_reader(input)?;
        for row in rows {
            if row.len() != width {
                return Err("wrong response width".into());
            }
            for v in row {
                out.push(match v {
                    serde_json::Value::Null => NA,
                    serde_json::Value::Number(n) => category(&n.to_string())?,
                    serde_json::Value::String(s) => category(&s)?,
                    _ => return Err("invalid JSON response".into()),
                })
            }
        }
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(columns.is_some())
            .trim(csv::Trim::All)
            .from_reader(input);
        let mut indices = Vec::new();
        if let Some(names) = columns {
            let header = reader.headers()?;
            for name in names.split(',') {
                let mut found = header.iter().enumerate().filter(|(_, h)| *h == name);
                let (i, _) = found
                    .next()
                    .ok_or_else(|| format!("unknown column {name}"))?;
                if found.next().is_some() || indices.contains(&i) {
                    return Err("ambiguous or repeated column".into());
                }
                indices.push(i)
            }
            if indices.len() != width {
                return Err("wrong number of columns".into());
            }
        }
        let mut row = csv::StringRecord::new();
        while reader.read_record(&mut row)? {
            if columns.is_none() {
                if row.len() != width {
                    return Err("wrong response width".into());
                }
                for s in &row {
                    out.push(category(s)?)
                }
            } else {
                for &i in &indices {
                    out.push(category(&row[i])?)
                }
            }
        }
    }
    if out.is_empty() {
        return Err("empty responses".into());
    }
    Ok(out)
}
