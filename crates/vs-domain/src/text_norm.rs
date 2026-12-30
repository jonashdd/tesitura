//! Pure-Rust Spanish spoken text normalizer for TTS (0 ms, 0 VRAM).
//!
//! Converts digits, percentages, currencies, clock times, ordinals,
//! common title/unit abbreviations, and thousands/decimal numbers into
//! natural spoken Spanish while preserving `[...]` inline acting tags
//! and punctuation verbatim.

/// Normalizes Spanish prose for TTS synthesis without modifying inline `[...]` tags.
pub fn normalize_spanish_for_tts(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 32);
    let mut seg_start = 0usize;
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(rel_close) = input[i..].find(']') {
                let close = i + rel_close + 1;
                if i > seg_start {
                    out.push_str(&normalize_segment(&input[seg_start..i]));
                }
                out.push_str(&input[i..close]);
                i = close;
                seg_start = close;
                continue;
            }
        }
        i += 1;
    }
    if seg_start < input.len() {
        out.push_str(&normalize_segment(&input[seg_start..]));
    }
    out
}

fn normalize_segment(s: &str) -> String {
    let mut res = String::with_capacity(s.len() + 24);
    let mut i = 0usize;
    let len = s.len();

    while i < len {
        // Keep URLs and emails intact.
        if let Some(token_end) = match_url_or_email(s, i) {
            res.push_str(&s[i..token_end]);
            i = token_end;
            continue;
        }

        // 1. Common prefixed currencies: US$300, USD 50, MX$500, $1,500.50, €120, £80
        if let Some((spoken, end)) = match_currency(s, i) {
            res.push_str(&spoken);
            i = end;
            continue;
        }

        // 2. Clock times: 3:30 PM, 14:00, 9:15 a.m., 12:05
        if let Some((spoken, end)) = match_time(s, i) {
            res.push_str(&spoken);
            i = end;
            continue;
        }

        // 3. Percentages: 45%, 12,5%, 3.5%
        if let Some((spoken, end)) = match_percentage(s, i) {
            res.push_str(&spoken);
            i = end;
            continue;
        }

        // 4. Ordinals: 1º, 1°, 1.º, 2ª, 2.ª .. 10º/10ª
        if let Some((spoken, end)) = match_ordinal(s, i) {
            res.push_str(&spoken);
            i = end;
            continue;
        }

        // 5. Common title abbreviations: Dr., Dra., Sr., Sra., Srta.
        if let Some((spoken, end)) = match_abbreviation(s, i) {
            res.push_str(spoken);
            i = end;
            continue;
        }

        // 6. Plain/thousands/decimal numbers optionally followed by unit abbreviations (km, cm, kg, hrs, hs, min)
        if let Some((spoken, end)) = match_number_and_unit(s, i) {
            res.push_str(&spoken);
            i = end;
            continue;
        }

        let ch = s[i..].chars().next().unwrap();
        res.push(ch);
        i += ch.len_utf8();
    }

    res
}

fn is_word_boundary_before(s: &str, idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = s[..idx].chars().next_back().unwrap();
    !prev.is_alphanumeric() && prev != '_'
}

fn is_word_boundary_after(s: &str, idx: usize) -> bool {
    if idx >= s.len() {
        return true;
    }
    let next = s[idx..].chars().next().unwrap();
    !next.is_alphanumeric() && next != '_'
}

fn match_url_or_email(s: &str, i: usize) -> Option<usize> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let rest = &s[i..];
    if rest.starts_with("http://") || rest.starts_with("https://") || rest.starts_with("www.") {
        let mut end = i;
        for ch in rest.chars() {
            if ch.is_whitespace() || matches!(ch, ',' | ';' | ')' | ']' | '"' | '»') {
                break;
            }
            end += ch.len_utf8();
        }
        return Some(end);
    }
    // Simple email detector: word chars + '@' + domain with '.'
    let next_ws = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let tok = &rest[..next_ws];
    let tok_trimmed = tok.trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')'));
    if let Some(at) = tok_trimmed.find('@') {
        if at > 0 && tok_trimmed[at + 1..].contains('.') && !tok_trimmed.contains("..") {
            return Some(i + tok_trimmed.len());
        }
    }
    None
}

/// Parses a number starting at `idx`, distinguishing thousands separators
/// (`1,500`, `1.500.000`) from decimal separators (`3.5`, `12,5`, `500.50`).
/// Returns `(int_part, optional_decimal_digits, end_byte_idx)`.
fn parse_numeric_span(s: &str, idx: usize) -> Option<(u64, Option<&str>, usize)> {
    let bytes = s.as_bytes();
    if idx >= bytes.len() || !bytes[idx].is_ascii_digit() {
        return None;
    }
    let mut i = idx;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }

    // Check for thousands groups: e.g. 1,500 or 1.500 or 12,345,678
    let mut int_digits = String::from(&s[idx..i]);
    if i + 3 < bytes.len() && (bytes[i] == b',' || bytes[i] == b'.') {
        let sep = bytes[i];
        let mut j = i;
        let mut valid_thousands = false;
        while j < bytes.len() && bytes[j] == sep {
            let group_start = j + 1;
            let mut group_end = group_start;
            while group_end < bytes.len() && bytes[group_end].is_ascii_digit() {
                group_end += 1;
            }
            if group_end - group_start == 3 {
                // Only treat single dot/comma + 3 digits as thousands if group_end isn't followed by another digit.
                // (For decimals like 3.1415 group_end - group_start is 4, so it won't match here.)
                int_digits.push_str(&s[group_start..group_end]);
                j = group_end;
                valid_thousands = true;
            } else {
                valid_thousands = false;
                break;
            }
        }
        if valid_thousands && int_digits.len() <= 9 {
            i = j;
        }
    }

    // If integer has > 9 digits, leave untouched (IDs, phone numbers, long codes).
    if int_digits.len() > 9 {
        return None;
    }
    let int_val = int_digits.parse::<u64>().ok()?;

    // Optional decimal part: `.` or `,` followed by 1..=4 digits
    let mut dec_opt: Option<&str> = None;
    if i + 1 < bytes.len() && (bytes[i] == b'.' || bytes[i] == b',') && bytes[i + 1].is_ascii_digit() {
        let d_start = i + 1;
        let mut d_end = d_start;
        while d_end < bytes.len() && bytes[d_end].is_ascii_digit() {
            d_end += 1;
        }
        let d_len = d_end - d_start;
        if d_len <= 4 {
            dec_opt = Some(&s[d_start..d_end]);
            i = d_end;
        }
    }

    Some((int_val, dec_opt, i))
}

fn match_currency(s: &str, i: usize) -> Option<(String, usize)> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let rest = &s[i..];
    let (prefix_len, sing, plur) = if rest.starts_with("US$") {
        (3, "dólar", "dólares")
    } else if rest.starts_with("USD ") || rest.starts_with("USD\u{a0}") {
        (4, "dólar", "dólares")
    } else if rest.starts_with("MX$") {
        (3, "peso", "pesos")
    } else if rest.starts_with("AR$") {
        (3, "peso", "pesos")
    } else if rest.starts_with('$') {
        (1, "peso", "pesos")
    } else if rest.starts_with('€') {
        (
            '€'.len_utf8(),
            "euro",
            "euros",
        )
    } else if rest.starts_with('£') {
        (
            '£'.len_utf8(),
            "libra",
            "libras",
        )
    } else {
        return None;
    };

    let mut num_start = i + prefix_len;
    while num_start < s.len() && s.as_bytes()[num_start] == b' ' {
        num_start += 1;
    }
    let (int_val, dec_opt, num_end) = parse_numeric_span(s, num_start)?;
    if !is_word_boundary_after(s, num_end) {
        return None;
    }

    let fem_currency = sing == "libra";
    let mut spoken = number_to_spanish(int_val, true, fem_currency);
    spoken.push(' ');
    spoken.push_str(if int_val == 1 { sing } else { plur });

    if let Some(dec) = dec_opt {
        if dec.len() == 2 {
            let cents = dec.parse::<u64>().unwrap_or(0);
            if cents > 0 {
                spoken.push_str(" con ");
                spoken.push_str(&number_to_spanish(cents, true, false));
                spoken.push_str(if cents == 1 { " centavo" } else { " centavos" });
            }
        } else {
            spoken = format!(
                "{} coma {} {}",
                number_to_spanish(int_val, false, false),
                decimal_digits_to_spanish(dec),
                plur
            );
        }
    }

    Some((spoken, num_end))
}

fn match_time(s: &str, i: usize) -> Option<(String, usize)> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let bytes = s.as_bytes();
    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
        return None;
    }
    let mut h_end = i;
    while h_end < bytes.len() && bytes[h_end].is_ascii_digit() && h_end - i < 2 {
        h_end += 1;
    }
    if h_end >= bytes.len() || bytes[h_end] != b':' {
        return None;
    }
    let m_start = h_end + 1;
    if m_start + 2 > bytes.len()
        || !bytes[m_start].is_ascii_digit()
        || !bytes[m_start + 1].is_ascii_digit()
    {
        return None;
    }
    let m_end = m_start + 2;
    if m_end < bytes.len() && bytes[m_end].is_ascii_digit() {
        return None;
    }
    // Reject HH:MM:SS (don't partially rewrite timestamps with seconds).
    if m_end < bytes.len() && bytes[m_end] == b':' {
        return None;
    }

    let hour: u64 = s[i..h_end].parse().ok()?;
    let minute: u64 = s[m_start..m_end].parse().ok()?;
    if hour > 23 || minute > 59 {
        return None;
    }

    let mut end = m_end;
    let mut suffix_phrase = "";
    let after = &s[m_end..];
    let ws_len = after.len() - after.trim_start_matches(' ').len();
    let cand = &after[ws_len..];
    let lower_cand = cand.to_ascii_lowercase();
    for (pat, label) in [
        ("a.m.", " de la mañana"),
        ("p.m.", " de la tarde"),
        ("a. m.", " de la mañana"),
        ("p. m.", " de la tarde"),
        ("am", " de la mañana"),
        ("pm", " de la tarde"),
    ] {
        if lower_cand.starts_with(pat) {
            let pat_end = m_end + ws_len + pat.len();
            if is_word_boundary_after(s, pat_end) {
                end = pat_end;
                suffix_phrase = if label == " de la tarde" && (hour >= 8 && hour < 12) {
                    " de la noche"
                } else {
                    label
                };
                break;
            }
        }
    }
    if suffix_phrase.is_empty() && !is_word_boundary_after(s, end) {
        return None;
    }

    let hour_word = number_to_spanish(hour, false, false);
    let min_word = match minute {
        0 => "en punto".to_string(),
        30 => "y media".to_string(),
        m => format!("y {}", number_to_spanish(m, false, false)),
    };
    Some((format!("{hour_word} {min_word}{suffix_phrase}"), end))
}

fn match_percentage(s: &str, i: usize) -> Option<(String, usize)> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let (int_val, dec_opt, num_end) = parse_numeric_span(s, i)?;
    let mut end = num_end;
    while end < s.len() && s.as_bytes()[end] == b' ' {
        end += 1;
    }
    if end >= s.len() || s.as_bytes()[end] != b'%' {
        return None;
    }
    end += 1;
    let spoken = if let Some(dec) = dec_opt {
        format!(
            "{} coma {} por ciento",
            number_to_spanish(int_val, false, false),
            decimal_digits_to_spanish(dec)
        )
    } else {
        format!("{} por ciento", number_to_spanish(int_val, false, false))
    };
    Some((spoken, end))
}

fn match_ordinal(s: &str, i: usize) -> Option<(String, usize)> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let bytes = s.as_bytes();
    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
        return None;
    }
    let mut j = i;
    while j < bytes.len() && bytes[j].is_ascii_digit() && j - i <= 2 {
        j += 1;
    }
    let num: usize = s[i..j].parse().ok()?;
    if !(1..=10).contains(&num) {
        return None;
    }
    let mut k = j;
    if k < s.len() && bytes[k] == b'.' {
        k += 1;
    }
    let ch = s[k..].chars().next()?;
    let fem = match ch {
        'º' | '°' => false,
        'ª' => true,
        _ => return None,
    };
    let end = k + ch.len_utf8();
    if !is_word_boundary_after(s, end) {
        return None;
    }
    const MASC: [&str; 10] = [
        "primero", "segundo", "tercero", "cuarto", "quinto", "sexto", "séptimo", "octavo",
        "noveno", "décimo",
    ];
    const FEM: [&str; 10] = [
        "primera", "segunda", "tercera", "cuarta", "quinta", "sexta", "séptima", "octava",
        "novena", "décima",
    ];
    let word = if fem { FEM[num - 1] } else { MASC[num - 1] };
    Some((word.to_string(), end))
}

fn match_abbreviation(s: &str, i: usize) -> Option<(&'static str, usize)> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let rest = &s[i..];
    for (abbr, spoken) in [
        ("Srta.", "Señorita"),
        ("Dra.", "Doctora"),
        ("Sra.", "Señora"),
        ("Dr.", "Doctor"),
        ("Sr.", "Señor"),
    ] {
        if rest.starts_with(abbr) && is_word_boundary_after(s, i + abbr.len()) {
            return Some((spoken, i + abbr.len()));
        }
    }
    None
}

fn match_number_and_unit(s: &str, i: usize) -> Option<(String, usize)> {
    if !is_word_boundary_before(s, i) {
        return None;
    }
    let (int_val, dec_opt, num_end) = parse_numeric_span(s, i)?;

    // Check optional post-number unit abbreviation separated by 1+ spaces (or attached for km/cm/kg)
    let after = &s[num_end..];
    let ws_len = after.len() - after.trim_start_matches(' ').len();
    let unit_cand = &after[ws_len..];
    let unit_match = [
        ("km", "kilómetro", "kilómetros"),
        ("cm", "centímetro", "centímetros"),
        ("kg", "kilogramo", "kilogramos"),
        ("hrs", "hora", "horas"),
        ("hs", "hora", "horas"),
        ("min", "minuto", "minutos"),
    ]
    .into_iter()
    .find(|(abbr, _, _)| {
        unit_cand.len() >= abbr.len()
            && unit_cand[..abbr.len()].eq_ignore_ascii_case(abbr)
            && is_word_boundary_after(s, num_end + ws_len + abbr.len())
            && (ws_len > 0 || matches!(*abbr, "km" | "cm" | "kg"))
    });

    if let Some((abbr, sing, plur)) = unit_match {
        let fem = sing == "hora";
        let end = num_end + ws_len + abbr.len();
        let spoken = if let Some(dec) = dec_opt {
            format!(
                "{} coma {} {}",
                number_to_spanish(int_val, false, false),
                decimal_digits_to_spanish(dec),
                plur
            )
        } else {
            format!(
                "{} {}",
                number_to_spanish(int_val, true, fem),
                if int_val == 1 { sing } else { plur }
            )
        };
        return Some((spoken, end));
    }

    if !is_word_boundary_after(s, num_end) {
        return None;
    }

    // Avoid rewriting leading-zero codes like "007" as "7".
    if s[i..].starts_with('0') && int_val > 0 && !s[i..].starts_with("0.") && !s[i..].starts_with("0,") {
        return None;
    }

    let spoken = if let Some(dec) = dec_opt {
        format!(
            "{} coma {}",
            number_to_spanish(int_val, false, false),
            decimal_digits_to_spanish(dec)
        )
    } else {
        number_to_spanish(int_val, false, false)
    };
    Some((spoken, num_end))
}

fn decimal_digits_to_spanish(dec: &str) -> String {
    if dec.starts_with('0') || dec.len() > 2 {
        return dec
            .chars()
            .filter_map(|c| c.to_digit(10))
            .map(|d| number_to_spanish(d as u64, false, false))
            .collect::<Vec<_>>()
            .join(" ");
    }
    let val = dec.parse::<u64>().unwrap_or(0);
    number_to_spanish(val, false, false)
}

/// Converts an integer in `0..=999_999_999` into natural Spanish words.
/// `apocope`: if true, uses `un`/`veintiún`/`treinta y un` before a noun.
/// `feminine`: if true, uses `una`/`doscientas`/etc.
pub fn number_to_spanish(n: u64, apocope: bool, feminine: bool) -> String {
    if n == 0 {
        return "cero".to_string();
    }
    if n > 999_999_999 {
        return n.to_string();
    }

    let millions = n / 1_000_000;
    let rem_m = n % 1_000_000;
    let thousands = rem_m / 1_000;
    let rem_k = rem_m % 1_000;

    let mut parts: Vec<String> = Vec::new();
    if millions == 1 {
        parts.push("un millón".to_string());
    } else if millions > 1 {
        parts.push(format!("{} millones", under_thousand(millions, true, false)));
    }

    if thousands == 1 {
        parts.push("mil".to_string());
    } else if thousands > 1 {
        parts.push(format!("{} mil", under_thousand(thousands, true, feminine)));
    }

    if rem_k > 0 {
        parts.push(under_thousand(rem_k, apocope, feminine));
    }

    parts.join(" ")
}

fn under_thousand(n: u64, apocope: bool, feminine: bool) -> String {
    debug_assert!(n > 0 && n < 1000);
    if n == 100 {
        return "cien".to_string();
    }
    let h = n / 100;
    let rem = n % 100;
    let mut parts = Vec::new();
    if h > 0 {
        let word = match h {
            1 => "ciento",
            2 => if feminine { "doscientas" } else { "doscientos" },
            3 => if feminine { "trescientas" } else { "trescientos" },
            4 => if feminine { "cuatrocientas" } else { "cuatrocientos" },
            5 => if feminine { "quinientas" } else { "quinientos" },
            6 => if feminine { "seiscientas" } else { "seiscientos" },
            7 => if feminine { "setecientas" } else { "setecientos" },
            8 => if feminine { "ochocientas" } else { "ochocientos" },
            9 => if feminine { "novecientas" } else { "novecientos" },
            _ => "",
        };
        parts.push(word.to_string());
    }
    if rem > 0 {
        parts.push(under_hundred(rem, apocope, feminine));
    }
    parts.join(" ")
}

fn under_hundred(n: u64, apocope: bool, feminine: bool) -> String {
    debug_assert!(n > 0 && n < 100);
    let one = if feminine {
        "una"
    } else if apocope {
        "un"
    } else {
        "uno"
    };
    match n {
        1 => one.to_string(),
        2 => "dos".to_string(),
        3 => "tres".to_string(),
        4 => "cuatro".to_string(),
        5 => "cinco".to_string(),
        6 => "seis".to_string(),
        7 => "siete".to_string(),
        8 => "ocho".to_string(),
        9 => "nueve".to_string(),
        10 => "diez".to_string(),
        11 => "once".to_string(),
        12 => "doce".to_string(),
        13 => "trece".to_string(),
        14 => "catorce".to_string(),
        15 => "quince".to_string(),
        16 => "dieciséis".to_string(),
        17 => "diecisiete".to_string(),
        18 => "dieciocho".to_string(),
        19 => "diecinueve".to_string(),
        20 => "veinte".to_string(),
        21 => if feminine { "veintiuna" } else if apocope { "veintiún" } else { "veintiuno" }.to_string(),
        22 => "veintidós".to_string(),
        23 => "veintitrés".to_string(),
        24 => "veinticuatro".to_string(),
        25 => "veinticinco".to_string(),
        26 => "veintiséis".to_string(),
        27 => "veintisiete".to_string(),
        28 => "veintiocho".to_string(),
        29 => "veintinueve".to_string(),
        30..=99 => {
            let t = match n / 10 {
                3 => "treinta",
                4 => "cuarenta",
                5 => "cincuenta",
                6 => "sesenta",
                7 => "setenta",
                8 => "ochenta",
                9 => "noventa",
                _ => "",
            };
            let u = n % 10;
            if u == 0 {
                t.to_string()
            } else {
                format!("{t} y {}", under_hundred(u, apocope, feminine))
            }
        }
        _ => unreachable!(),
    }
}
