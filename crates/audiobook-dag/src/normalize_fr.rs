//! Pure-Rust French literary & Hard Sci-Fi pre-TTS text normalizer (`0 VRAM`, deterministic).
//!
//! Expands typography, abbreviations, contextual Roman numerals, coordinates, temperatures,
//! French enumerations (`1°` -> `primo`), time expressions, scientific powers (`10^-9`),
//! chemical formulas (`CO₂`), SI/scientific/computing units (with French singular/plural agreement),
//! fractions, decimals, ordinals, and cardinal numbers up to `10^12` into speakable French prose
//! before neural TTS synthesis.
//!
//! Also provides [`scan_french_tts_hazards`] to audit any chapter or entire novel (public domain
//! or local Hard Sci-Fi ebooks) for remaining digits, symbols, abbreviations, or acronyms.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Structured audit report of residual TTS hazards after running [`normalize_fr_for_tts`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NormalizationAuditReport {
    pub input_chars: usize,
    pub output_chars: usize,
    pub residual_digit_tokens: BTreeMap<String, usize>,
    pub residual_symbol_counts: BTreeMap<String, usize>,
    pub acronyms_detected: BTreeMap<String, usize>,
    pub residual_abbrev_tokens: BTreeMap<String, usize>,
}

/// Convert an unsigned integer (full `u64` range) to natural, unambiguous French cardinal words.
///
/// Uses unambiguous `"<N> milliards"` across `10^12..10^15` (avoiding English/French false-friend
/// confusion on `"billion"`) and `"billiard(s)"` above `10^15`.
pub fn fr_int_to_words(n: u64) -> String {
    if n == 0 {
        return "zéro".to_string();
    }
    let mut parts = Vec::new();
    let quadrillions = n / 1_000_000_000_000_000;
    let rem_q = n % 1_000_000_000_000_000;
    let billions = rem_q / 1_000_000_000;
    let rem_b = rem_q % 1_000_000_000;
    let millions = rem_b / 1_000_000;
    let rem_m = rem_b % 1_000_000;
    let thousands = rem_m / 1_000;
    let under_k = rem_m % 1_000;

    if quadrillions > 0 {
        parts.push(fr_int_to_words(quadrillions));
        parts.push(if quadrillions == 1 {
            "billiard".to_string()
        } else {
            "billiards".to_string()
        });
    }
    if billions > 0 {
        parts.push(if billions < 1000 {
            fr_under_1000(billions, false)
        } else {
            fr_int_to_words(billions)
        });
        parts.push(if billions == 1 {
            "milliard".to_string()
        } else {
            "milliards".to_string()
        });
    }
    if millions > 0 {
        parts.push(fr_under_1000(millions, false));
        parts.push(if millions == 1 {
            "million".to_string()
        } else {
            "millions".to_string()
        });
    }
    if thousands > 0 {
        if thousands == 1 {
            parts.push("mille".to_string());
        } else {
            parts.push(fr_under_1000(thousands, false));
            parts.push("mille".to_string());
        }
    }
    if under_k > 0 {
        parts.push(fr_under_1000(under_k, true));
    }
    parts.join(" ")
}

fn fr_under_1000(n: u64, final_group: bool) -> String {
    debug_assert!(n < 1000);
    if n == 0 {
        return String::new();
    }
    let hundreds = n / 100;
    let rem = n % 100;
    let mut parts = Vec::new();
    if hundreds == 1 {
        parts.push("cent".to_string());
    } else if hundreds > 1 {
        parts.push(fr_under_100(hundreds, false));
        if rem == 0 && final_group {
            parts.push("cents".to_string());
        } else {
            parts.push("cent".to_string());
        }
    }
    if rem > 0 {
        parts.push(fr_under_100(rem, final_group));
    }
    parts.join(" ")
}

fn fr_under_100(n: u64, final_group: bool) -> String {
    const UNITS: [&str; 20] = [
        "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
        "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit",
        "dix-neuf",
    ];
    const TENS: [&str; 10] = [
        "",
        "dix",
        "vingt",
        "trente",
        "quarante",
        "cinquante",
        "soixante",
        "soixante",
        "quatre-vingt",
        "quatre-vingt",
    ];

    if n < 20 {
        return UNITS[n as usize].to_string();
    }
    let t = (n / 10) as usize;
    let u = (n % 10) as usize;
    match t {
        2..=6 => match u {
            0 => TENS[t].to_string(),
            1 => format!("{}-et-un", TENS[t]),
            _ => format!("{}-{}", TENS[t], UNITS[u]),
        },
        7 => match u {
            1 => "soixante-et-onze".to_string(),
            _ => format!("soixante-{}", UNITS[10 + u]),
        },
        8 => match u {
            0 => {
                if final_group {
                    "quatre-vingts".to_string()
                } else {
                    "quatre-vingt".to_string()
                }
            }
            _ => format!("quatre-vingt-{}", UNITS[u]),
        },
        9 => format!("quatre-vingt-{}", UNITS[10 + u]),
        _ => String::new(),
    }
}

/// Convert a positive integer to its French ordinal (`1` -> `premier`/`première`, `19` -> `dix-neuvième`).
pub fn fr_ordinal_to_words(n: u64, feminine: bool) -> String {
    if n == 1 {
        return if feminine {
            "première".to_string()
        } else {
            "premier".to_string()
        };
    }
    let base = fr_int_to_words(n);
    if base.ends_with("cinq") {
        return format!("{base}uième");
    }
    if base.ends_with("neuf") {
        let stem = base.trim_end_matches('f');
        return format!("{stem}vième");
    }
    if base.ends_with("vingts") || base.ends_with("cents") {
        let stem = base.trim_end_matches('s');
        return format!("{stem}ième");
    }
    if let Some(stem) = base.strip_suffix('e') {
        return format!("{stem}ième");
    }
    format!("{base}ième")
}

/// Speak a signed decimal number (`-273,15` or `2.1167`) in idiomatic French.
pub fn fr_decimal_to_words(negative: bool, int_part: u64, frac_digits: &str) -> String {
    let mut out = String::new();
    if negative {
        out.push_str("moins ");
    }
    out.push_str(&fr_int_to_words(int_part));
    if !frac_digits.is_empty() {
        out.push_str(" virgule ");
        let leading_zeros = frac_digits.chars().take_while(|&c| c == '0').count();
        if leading_zeros == frac_digits.len() {
            let zeros = vec!["zéro"; leading_zeros].join(" ");
            out.push_str(&zeros);
        } else if frac_digits.len() >= 4 {
            // Long scientific decimals (e.g. `2.1167` or `0.3248`) read cleaner digit-by-digit.
            let digits: Vec<String> = frac_digits
                .chars()
                .filter_map(|c| c.to_digit(10))
                .map(|d| fr_int_to_words(d as u64))
                .collect();
            out.push_str(&digits.join(" "));
        } else {
            for _ in 0..leading_zeros {
                out.push_str("zéro ");
            }
            if let Ok(fv) = frac_digits[leading_zeros..].parse::<u64>() {
                out.push_str(&fr_int_to_words(fv));
            }
        }
    }
    out
}

/// Parse a strict classical Roman numeral (`1..=3999`), returning `None` on invalid forms.
pub fn parse_roman_numeral(s: &str) -> Option<u64> {
    if s.is_empty()
        || !s
            .chars()
            .all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M'))
    {
        return None;
    }
    let val = |c: char| -> u64 {
        match c {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'D' => 500,
            'M' => 1000,
            _ => 0,
        }
    };
    let chars: Vec<char> = s.chars().collect();
    let mut total = 0u64;
    let mut i = 0;
    while i < chars.len() {
        let cur = val(chars[i]);
        let next = if i + 1 < chars.len() {
            val(chars[i + 1])
        } else {
            0
        };
        if cur < next {
            // Valid subtractive pairs only
            if !matches!(
                (chars[i], chars[i + 1]),
                ('I', 'V') | ('I', 'X') | ('X', 'L') | ('X', 'C') | ('C', 'D') | ('C', 'M')
            ) {
                return None;
            }
            total += next - cur;
            i += 2;
        } else {
            total += cur;
            i += 1;
        }
    }
    if (1..=3999).contains(&total) && to_canonical_roman(total) == s {
        Some(total)
    } else {
        None
    }
}

fn to_canonical_roman(mut n: u64) -> String {
    const TABLE: [(u64, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for &(v, sym) in &TABLE {
        while n >= v {
            out.push_str(sym);
            n -= v;
        }
    }
    out
}

fn superscript_to_ascii(s: &str) -> Option<String> {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '⁻' => out.push('-'),
            '⁺' => out.push('+'),
            '⁰' => out.push('0'),
            '¹' => out.push('1'),
            '²' => out.push('2'),
            '³' => out.push('3'),
            '⁴' => out.push('4'),
            '⁵' => out.push('5'),
            '⁶' => out.push('6'),
            '⁷' => out.push('7'),
            '⁸' => out.push('8'),
            '⁹' => out.push('9'),
            _ => return None,
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn lookup_unit(unit: &str) -> Option<(&'static str, &'static str)> {
    // Returns `(singular, plural)` French spoken form.
    match unit {
        // Compound rates & densities
        "km/s" => Some(("kilomètre par seconde", "kilomètres par seconde")),
        "km/h" => Some(("kilomètre par heure", "kilomètres par heure")),
        "m/s" => Some(("mètre par seconde", "mètres par seconde")),
        "m/s²" | "m/s2" => Some(("mètre par seconde carré", "mètres par seconde carré")),
        "rad/s" => Some(("radian par seconde", "radians par seconde")),
        "tr/min" => Some(("tour par minute", "tours par minute")),
        "W/m²" | "W/m2" => Some(("watt par mètre carré", "watts par mètre carré")),
        "kWh/m²" => Some((
            "kilowattheure par mètre carré",
            "kilowattheures par mètre carré",
        )),
        "g/cm³" | "g/cm3" => Some(("gramme par centimètre cube", "grammes par centimètre cube")),
        "kg/m³" | "kg/m3" => Some(("kilogramme par mètre cube", "kilogrammes par mètre cube")),
        "Mo/s" => Some(("mégaoctet par seconde", "mégaoctets par seconde")),
        "Go/s" => Some(("gigaoctet par seconde", "gigaoctets par seconde")),
        "bits/s" | "b/s" => Some(("bit par seconde", "bits par seconde")),
        // Area & volume
        "km²" => Some(("kilomètre carré", "kilomètres carrés")),
        "m²" => Some(("mètre carré", "mètres carrés")),
        "cm²" => Some(("centimètre carré", "centimètres carrés")),
        "mm²" => Some(("millimètre carré", "millimètres carrés")),
        "m³" => Some(("mètre cube", "mètres cubes")),
        "cm³" => Some(("centimètre cube", "centimètres cubes")),
        "mm³" => Some(("millimètre cube", "millimètres cubes")),
        // Length
        "km" => Some(("kilomètre", "kilomètres")),
        "cm" => Some(("centimètre", "centimètres")),
        "mm" => Some(("millimètre", "millimètres")),
        "µm" | "μm" | "um" => Some(("micromètre", "micromètres")),
        "nm" => Some(("nanomètre", "nanomètres")),
        "pm" => Some(("picomètre", "picomètres")),
        "m" => Some(("mètre", "mètres")),
        // Mass
        "kg" => Some(("kilogramme", "kilogrammes")),
        "mg" => Some(("milligramme", "milligrammes")),
        "µg" | "μg" => Some(("microgramme", "microgrammes")),
        "gr" | "g" => Some(("gramme", "grammes")),
        // Time
        "ms" => Some(("milliseconde", "millisecondes")),
        "µs" | "μs" => Some(("microseconde", "microsecondes")),
        "ns" => Some(("nanoseconde", "nanosecondes")),
        "ps" => Some(("picoseconde", "picosecondes")),
        "min" => Some(("minute", "minutes")),
        "sec" | "s" => Some(("seconde", "secondes")),
        // Frequency, energy, power, electromagnetism, pressure
        "Hz" => Some(("hertz", "hertz")),
        "kHz" => Some(("kilohertz", "kilohertz")),
        "MHz" => Some(("mégahertz", "mégahertz")),
        "GHz" => Some(("gigahertz", "gigahertz")),
        "THz" => Some(("térahertz", "térahertz")),
        "eV" => Some(("électronvolt", "électronvolts")),
        "keV" => Some(("kiloélectronvolt", "kiloélectronvolts")),
        "MeV" => Some(("mégaélectronvolt", "mégaélectronvolts")),
        "GeV" => Some(("gigaélectronvolt", "gigaélectronvolts")),
        "TeV" => Some(("téraélectronvolt", "téraélectronvolts")),
        "kWh" => Some(("kilowattheure", "kilowattheures")),
        "MWh" => Some(("mégawattheure", "mégawattheures")),
        "kW" => Some(("kilowatt", "kilowatts")),
        "MW" => Some(("mégawatt", "mégawatts")),
        "GW" => Some(("gigawatt", "gigawatts")),
        "TW" => Some(("térawatt", "térawatts")),
        "W" => Some(("watt", "watts")),
        "mV" => Some(("millivolt", "millivolts")),
        "kV" => Some(("kilovolt", "kilovolts")),
        "MV" => Some(("mégavolt", "mégavolts")),
        "V" => Some(("volt", "volts")),
        "mA" => Some(("milliampère", "milliampères")),
        "A" => Some(("ampère", "ampères")),
        "Ω" => Some(("ohm", "ohms")),
        "kPa" => Some(("kilopascal", "kilopascals")),
        "MPa" => Some(("mégapascal", "mégapascals")),
        "GPa" => Some(("gigapascal", "gigapascals")),
        "Pa" => Some(("pascal", "pascals")),
        "bar" => Some(("bar", "bars")),
        "atm" => Some(("atmosphère", "atmosphères")),
        "mol" => Some(("mole", "moles")),
        "dB" => Some(("décibel", "décibels")),
        "K" => Some(("kelvin", "kelvins")),
        // Astronomy & computing
        "UA" => Some(("unité astronomique", "unités astronomiques")),
        "al" => Some(("année-lumière", "années-lumière")),
        "pc" => Some(("parsec", "parsecs")),
        "Ko" | "ko" => Some(("kilooctet", "kilooctets")),
        "Mo" => Some(("mégaoctet", "mégaoctets")),
        "Go" => Some(("gigaoctet", "gigaoctets")),
        "To" => Some(("téraoctet", "téraoctets")),
        "Po" => Some(("pétaoctet", "pétaoctets")),
        "Mbps" => Some(("mégabit par seconde", "mégabits par seconde")),
        "Gbps" => Some(("gigabit par seconde", "gigabits par seconde")),
        "Tbps" => Some(("térabit par seconde", "térabits par seconde")),
        "bits" => Some(("bit", "bits")),
        "bit" => Some(("bit", "bits")),
        _ => None,
    }
}

fn is_plural_quantity(int_part: u64, frac_digits: &str) -> bool {
    // French plural starts strictly at >= 2 (so 0, 1, 1.5 are singular: "un virgule cinq kilomètre").
    let _ = frac_digits;
    int_part >= 2
}

fn is_roman_context_prefix(word: &str) -> bool {
    let lower = word
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_lowercase();
    matches!(
        lower.as_str(),
        "chapitre"
            | "livre"
            | "tome"
            | "partie"
            | "acte"
            | "scène"
            | "scene"
            | "section"
            | "article"
            | "annexe"
            | "volume"
            | "louis"
            | "henri"
            | "charles"
            | "françois"
            | "francois"
            | "napoléon"
            | "napoleon"
            | "philippe"
            | "georges"
            | "édouard"
            | "edouard"
            | "élisabeth"
            | "elisabeth"
            | "pie"
            | "jean"
            | "pape"
            | "roi"
            | "siècle"
            | "siecle"
    )
}

fn split_outer_punct(tok: &str) -> (&str, &str, &str) {
    let lead_end = tok
        .char_indices()
        .find(|&(_, c)| !matches!(c, '(' | '[' | '{' | '«' | '"' | '“' | '\'' | '’'))
        .map(|(i, _)| i)
        .unwrap_or(tok.len());
    let rest = &tok[lead_end..];
    // Preserve trailing period only if part of known abbreviations; handle generically later.
    let mut trail_start = rest.len();
    for (idx, ch) in rest.char_indices().rev() {
        if matches!(
            ch,
            ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '»' | '"' | '”' | '…'
        ) {
            trail_start = idx;
        } else {
            break;
        }
    }
    (&tok[..lead_end], &rest[..trail_start], &rest[trail_start..])
}

fn strip_trailing_period(core: &str) -> (&str, &str) {
    if let Some(stem) = core.strip_suffix("...") {
        return (stem, "...");
    }
    let mut end = core.len();
    for (idx, ch) in core.char_indices().rev() {
        if matches!(ch, '.' | ')' | ']' | '}' | '»' | '"' | '”') {
            end = idx;
        } else {
            break;
        }
    }
    (&core[..end], &core[end..])
}

fn parse_signed_number(s: &str) -> Option<(bool, u64, String)> {
    if s.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(r) = s.strip_prefix('-').or_else(|| s.strip_prefix('−')) {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    if body.is_empty() {
        return None;
    }

    // Detect decimal separator (`,` or `.`), avoiding multi-dot versions like `1.2.3`.
    let sep_count = body.chars().filter(|&c| c == ',' || c == '.').count();
    if sep_count > 1 {
        // Could be thousands grouping like `1.000.000`
        if body.chars().all(|c| c.is_ascii_digit() || c == '.') {
            let clean: String = body.chars().filter(|c| c.is_ascii_digit()).collect();
            let int_v = clean.parse::<u64>().ok()?;
            return Some((neg, int_v, String::new()));
        }
        return None;
    }
    if let Some(pos) = body.find([',', '.']) {
        let left = &body[..pos];
        let right = &body[pos + 1..];
        if left.is_empty()
            || right.is_empty()
            || !left.chars().all(|c| c.is_ascii_digit())
            || !right.chars().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        let int_v = left.parse::<u64>().ok()?;
        Some((neg, int_v, right.to_string()))
    } else if body.chars().all(|c| c.is_ascii_digit()) {
        let int_v = body.parse::<u64>().ok()?;
        Some((neg, int_v, String::new()))
    } else {
        None
    }
}

fn try_expand_scientific_notation(core: &str) -> Option<String> {
    // Matches `10^6`, `10^-9`, `10⁶`, `10⁻⁹`, `2,5×10^8`, `2.5x10^-6`, `2.5e-6`, `1.2E+9`
    // 1. Mantissa × 10^exp
    for sep in ['×', 'x', '*'] {
        if let Some((left, right)) = core.split_once(sep) {
            if let (Some((neg_m, int_m, frac_m)), Some(exp_spoken)) =
                (parse_signed_number(left), try_expand_power_of_ten(right))
            {
                let mantissa = fr_decimal_to_words(neg_m, int_m, &frac_m);
                return Some(format!("{mantissa} fois {exp_spoken}"));
            }
        }
    }
    // 2. Pure power of ten (`10^6`, `10^-9`, `10⁶`, `10⁻⁹`)
    if let Some(spoken) = try_expand_power_of_ten(core) {
        return Some(spoken);
    }
    // 3. Engineering `e`/`E` notation (`2.5e-6`, `1e9`, `3,2E+8`)
    if let Some(idx) = core.find(['e', 'E']) {
        let left = &core[..idx];
        let right = &core[idx + 1..];
        if !left.is_empty()
            && !right.is_empty()
            && right
                .chars()
                .all(|c| c.is_ascii_digit() || c == '-' || c == '+')
            && right.chars().any(|c| c.is_ascii_digit())
        {
            if let (Some((neg_m, int_m, frac_m)), Ok(exp_i)) =
                (parse_signed_number(left), right.parse::<i64>())
            {
                let mantissa = fr_decimal_to_words(neg_m, int_m, &frac_m);
                let exp_w = if exp_i < 0 {
                    format!("moins {}", fr_int_to_words(exp_i.unsigned_abs()))
                } else {
                    fr_int_to_words(exp_i as u64)
                };
                return Some(format!("{mantissa} fois dix puissance {exp_w}"));
            }
        }
    }
    None
}

fn try_expand_power_of_ten(s: &str) -> Option<String> {
    if let Some(rest) = s.strip_prefix("10^") {
        let exp_i = rest.parse::<i64>().ok()?;
        let exp_w = if exp_i < 0 {
            format!("moins {}", fr_int_to_words(exp_i.unsigned_abs()))
        } else {
            fr_int_to_words(exp_i as u64)
        };
        return Some(format!("dix puissance {exp_w}"));
    }
    if let Some(rest) = s.strip_prefix("10") {
        if let Some(ascii_exp) = superscript_to_ascii(rest) {
            let exp_i = ascii_exp.parse::<i64>().ok()?;
            let exp_w = if exp_i < 0 {
                format!("moins {}", fr_int_to_words(exp_i.unsigned_abs()))
            } else {
                fr_int_to_words(exp_i as u64)
            };
            return Some(format!("dix puissance {exp_w}"));
        }
    }
    None
}

fn try_expand_chemical(core: &str) -> Option<&'static str> {
    match core {
        "CO₂" | "CO2" => Some("C O deux"),
        "H₂O" | "H2O" => Some("H deux O"),
        "O₂" | "O2" => Some("O deux"),
        "O₃" | "O3" => Some("O trois"),
        "N₂" | "N2" => Some("N deux"),
        "H₂" | "H2" => Some("H deux"),
        "CH₄" | "CH4" => Some("C H quatre"),
        "NH₃" | "NH3" => Some("N H trois"),
        "CO" => None,
        "H₂SO₄" => Some("H deux S O quatre"),
        "NaCl" => Some("N a C l"),
        _ => None,
    }
}

fn try_expand_time_token(core: &str) -> Option<String> {
    // Matches `14h30`, `6h15`, `8h`, `14h00`, `1h05`
    let idx = core.find(['h', 'H'])?;
    let left = &core[..idx];
    let right = &core[idx + 1..];
    if left.is_empty() || !left.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if !right.is_empty() && !right.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let hh = left.parse::<u64>().ok()?;
    if hh > 24 {
        return None;
    }
    let h_str = match hh {
        0 => "minuit".to_string(),
        1 => "une heure".to_string(),
        _ => format!("{} heures", fr_int_to_words(hh)),
    };
    if right.is_empty() {
        return Some(h_str);
    }
    let mm = right.parse::<u64>().ok()?;
    if mm >= 60 {
        return None;
    }
    if mm == 0 {
        Some(h_str)
    } else {
        Some(format!("{h_str} {}", fr_int_to_words(mm)))
    }
}

fn try_expand_fraction(core: &str) -> Option<String> {
    let (num_s, den_s) = core.split_once('/')?;
    if num_s.is_empty()
        || den_s.is_empty()
        || !num_s.chars().all(|c| c.is_ascii_digit())
        || !den_s.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let num = num_s.parse::<u64>().ok()?;
    let den = den_s.parse::<u64>().ok()?;
    if den == 0 || num == 0 || den > 1000 {
        return None;
    }
    let num_w = fr_int_to_words(num);
    let den_w = match den {
        2 => {
            if num == 1 {
                "demi".to_string()
            } else {
                "demis".to_string()
            }
        }
        3 => "tiers".to_string(),
        4 => {
            if num == 1 {
                "quart".to_string()
            } else {
                "quarts".to_string()
            }
        }
        _ => {
            let ord = fr_ordinal_to_words(den, false);
            if num > 1 {
                format!("{ord}s")
            } else {
                ord
            }
        }
    };
    Some(format!("{num_w} {den_w}"))
}

fn try_expand_numeric_ordinal(core: &str) -> Option<String> {
    let (digits, suffix) = {
        let split = core
            .char_indices()
            .find(|&(_, c)| !c.is_ascii_digit())
            .map(|(i, _)| i)?;
        (&core[..split], &core[split..])
    };
    if digits.is_empty() {
        return None;
    }
    let n = digits.parse::<u64>().ok()?;
    if n == 0 || n > 10_000 {
        return None;
    }
    match suffix {
        "er" | "ᵉʳ" if n == 1 => Some("premier".to_string()),
        "re" | "ère" | "ʳᵉ" if n == 1 => Some("première".to_string()),
        "e" | "ème" | "ième" | "ᵉ" | "nd" | "nde" => {
            if suffix == "nd" && n == 2 {
                Some("second".to_string())
            } else if suffix == "nde" && n == 2 {
                Some("seconde".to_string())
            } else {
                Some(fr_ordinal_to_words(n, false))
            }
        }
        _ => None,
    }
}

fn try_expand_roman_ordinal(core: &str) -> Option<String> {
    let suffixes: &[(&str, bool)] = &[
        ("ème", false),
        ("ième", false),
        ("ère", true),
        ("er", false),
        ("re", true),
        ("e", false),
        ("ᵉ", false),
    ];
    for &(suf, fem) in suffixes {
        if let Some(stem) = core.strip_suffix(suf) {
            if let Some(val) = parse_roman_numeral(stem) {
                if val <= 50 {
                    // Guard against French word `"Je"` / `"Le"` / `"Ce"` / `"De"` / `"Me"`!
                    if stem.len() == 1 && !matches!(stem, "I" | "V" | "X") {
                        return None;
                    }
                    if stem == "I" && suf == "e" {
                        return None;
                    }
                    return Some(fr_ordinal_to_words(val, fem));
                }
            }
        }
    }
    None
}

fn try_expand_attached_number_unit(core: &str) -> Option<String> {
    // Matches `4km`, `2.54cm`, `27°C`, `-273,15°C`, `40%`, `3,5‰`, `27°`, `7'`, `30"`, `2gr`, `256bits`
    let num_end = core
        .char_indices()
        .enumerate()
        .find(|&(pos, (_, c))| {
            let is_sign = pos == 0 && matches!(c, '-' | '−' | '+');
            !(is_sign || c.is_ascii_digit() || c == ',' || c == '.')
        })
        .map(|(_, (i, _))| i)?;
    if num_end == 0 {
        return None;
    }
    let num_s = &core[..num_end];
    let unit_s = &core[num_end..];
    let (neg, int_v, frac) = parse_signed_number(num_s)?;
    let num_words = fr_decimal_to_words(neg, int_v, &frac);
    let plural = is_plural_quantity(int_v, &frac);

    match unit_s {
        "%" => return Some(format!("{num_words} pour cent")),
        "‰" => return Some(format!("{num_words} pour mille")),
        "°C" => {
            let deg = if plural { "degrés" } else { "degré" };
            return Some(format!("{num_words} {deg} Celsius"));
        }
        "°F" => {
            let deg = if plural { "degrés" } else { "degré" };
            return Some(format!("{num_words} {deg} Fahrenheit"));
        }
        "°" => {
            let deg = if plural { "degrés" } else { "degré" };
            return Some(format!("{num_words} {deg}"));
        }
        "'" | "′" => {
            let m = if plural { "minutes" } else { "minute" };
            return Some(format!("{num_words} {m}"));
        }
        "\"" | "″" => {
            let s = if plural { "secondes" } else { "seconde" };
            return Some(format!("{num_words} {s}"));
        }
        "€" => {
            let cur = if plural { "euros" } else { "euro" };
            return Some(format!("{num_words} {cur}"));
        }
        "$" => {
            let cur = if plural { "dollars" } else { "dollar" };
            return Some(format!("{num_words} {cur}"));
        }
        "£" => {
            let cur = if plural { "livres" } else { "livre" };
            return Some(format!("{num_words} {cur}"));
        }
        _ => {}
    }

    if let Some((sg, pl)) = lookup_unit(unit_s) {
        let u = if plural { pl } else { sg };
        return Some(format!("{num_words} {u}"));
    }
    None
}

fn expand_abbrev(token: &str) -> Option<&'static str> {
    match token {
        "MM." => Some("Messieurs"),
        "M." => Some("Monsieur"),
        "Mmes" | "Mmes." => Some("Mesdames"),
        "Mme" | "Mme." => Some("Madame"),
        "Mlles" | "Mlles." => Some("Mesdemoiselles"),
        "Mlle" | "Mlle." => Some("Mademoiselle"),
        "Dr." => Some("Docteur"),
        "Pr." => Some("Professeur"),
        "Ste." | "Ste" => Some("Sainte"),
        "etc." => Some("et cætera"),
        "cf." => Some("confère"),
        "chap." => Some("chapitre"),
        "Chap." => Some("Chapitre"),
        "vol." => Some("volume"),
        "fig." => Some("figure"),
        "env." => Some("environ"),
        "n°" | "N°" => Some("numéro"),
        "nos" => None,
        "N.-E." => Some("nord-est"),
        "N.-O." => Some("nord-ouest"),
        "S.-E." => Some("sud-est"),
        "S.-O." => Some("sud-ouest"),
        "c.-à-d." => Some("c'est-à-dire"),
        _ => None,
    }
}

fn merge_french_thousands_tokens(tokens: Vec<String>) -> Vec<String> {
    // Merge French space-grouped numbers like `["(12", "000"]` or `["384", "400"]` into `["(12000"]`.
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let cur = &tokens[i];
        let (head_lead, head_core, head_trail) = split_outer_punct(cur);
        let is_head_num = head_trail.is_empty() && {
            let body = head_core
                .strip_prefix('-')
                .or_else(|| head_core.strip_prefix('−'))
                .unwrap_or(head_core);
            !body.is_empty() && body.len() <= 3 && body.chars().all(|c| c.is_ascii_digit())
        };
        if is_head_num && i + 1 < tokens.len() {
            let mut merged = format!("{head_lead}{head_core}");
            let mut j = i + 1;
            while j < tokens.len() {
                let (lead, core, trail) = split_outer_punct(&tokens[j]);
                let (stem, dot) = strip_trailing_period(core);
                if lead.is_empty() && stem.len() == 3 && stem.chars().all(|c| c.is_ascii_digit()) {
                    merged.push_str(stem);
                    j += 1;
                    if !dot.is_empty() || !trail.is_empty() {
                        merged.push_str(dot);
                        merged.push_str(trail);
                        break;
                    }
                } else {
                    break;
                }
            }
            if j > i + 1 {
                out.push(merged);
                i = j;
                continue;
            }
        }
        out.push(cur.clone());
        i += 1;
    }
    out
}

/// Full Pure-Rust French literary & Hard Sci-Fi text normalizer for TTS synthesis.
///
/// Safe to run on both 19th-century classics (H. G. Wells, Jules Verne) and modern technical
/// or science-fiction prose without mutating normal French words.
pub fn normalize_fr_for_tts(raw: &str) -> String {
    let mut s = raw
        .replace(['\u{00A0}', '\u{202F}'], " ")
        .trim()
        .to_string();

    // Strip leading dialogue dashes if any remained
    while let Some(rest) = s
        .strip_prefix("--")
        .or_else(|| s.strip_prefix('—'))
        .or_else(|| s.strip_prefix('–'))
    {
        s = rest.trim_start().to_string();
    }

    // Replace multi-dot Gutenberg ellipses (`.....`) with clean `...`
    while s.contains("....") {
        s = s.replace("....", "...");
    }
    // Replace inline double-hyphens (`artificiel--creux--avec`) with French em-dash
    s = s.replace("--", " — ");
    // Strip markdown italics underscores (`_been_`)
    s = s.replace('_', "");
    // Multi-word fixed historical/editorial abbreviations
    s = s
        .replace("av. J.-C.", "avant Jésus-Christ")
        .replace("apr. J.-C.", "après Jésus-Christ")
        .replace("St-", "Saint-")
        .replace("Ste-", "Sainte-");

    // Strip numeric editorial footnote markers like `[12]`, `word.(1)`, `(2)Word`, split glued
    // `1983.(Non` / `1erjanvier`, and normalize spaced/unspaced digital clocks (`11 : 03 : 17.154`).
    s = strip_numeric_bracket_footnotes(&s);
    s = preprocess_epub_glues_and_clocks(&s);

    let raw_tokens: Vec<String> = s.split_whitespace().map(str::to_string).collect();
    let tokens = merge_french_thousands_tokens(raw_tokens);
    let n = tokens.len();
    let mut out: Vec<String> = Vec::with_capacity(n + 8);
    let mut i = 0usize;

    while i < n {
        let tok = &tokens[i];
        let (lead, core_with_dot, trail) = split_outer_punct(tok);

        // 0. Exact abbreviation check BEFORE stripping trailing period (`MM.`, `M.`, `Dr.`, `etc.`)
        if let Some(exp) = expand_abbrev(core_with_dot) {
            out.push(format!("{lead}{exp}{trail}"));
            i += 1;
            continue;
        }
        // `Dr` / `Pr` without period before a capitalized proper name
        if matches!(core_with_dot, "Dr" | "Pr")
            && i + 1 < n
            && tokens[i + 1]
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase())
        {
            let exp = if core_with_dot == "Dr" {
                "Docteur"
            } else {
                "Professeur"
            };
            out.push(format!("{lead}{exp}{trail}"));
            i += 1;
            continue;
        }

        // Handle French redacted year like Verne's `"186."` -> keep readable `"mille huit cent soixante et quelques"`
        if core_with_dot.len() == 4
            && core_with_dot.ends_with('.')
            && core_with_dot[..3].chars().all(|c| c.is_ascii_digit())
            && core_with_dot.starts_with("18")
        {
            if let Ok(decade) = format!("{}0", &core_with_dot[..3]).parse::<u64>() {
                out.push(format!(
                    "{lead}{} et quelques{trail}",
                    fr_int_to_words(decade)
                ));
                i += 1;
                continue;
            }
        }

        let (core, dot) = strip_trailing_period(core_with_dot);

        // 1. Standalone symbols
        if let Some(sym_spoken) = match core {
            "×" => Some("fois"),
            "±" => Some("plus ou moins"),
            "≈" => Some("environ"),
            "≠" => Some("différent de"),
            "≤" => Some("inférieur ou égal à"),
            "≥" => Some("supérieur ou égal à"),
            "∞" => Some("infini"),
            "§" => Some("paragraphe"),
            "&" => Some("et"),
            _ => None,
        } {
            out.push(format!("{lead}{sym_spoken}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 2. Chemical formulas (`CO₂`, `H₂O`, `CH₄`, ...)
        if let Some(chem) = try_expand_chemical(core) {
            out.push(format!("{lead}{chem}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 3. Multi-token scientific notation: `2,5 × 10^8` or `2,5 × 10⁸` (+ optional following unit)
        if i + 2 < n && matches!(tokens[i + 1].as_str(), "×" | "x" | "*") {
            let (n_lead, n_core_dot, n_trail) = split_outer_punct(&tokens[i + 2]);
            let (n_core, n_dot) = strip_trailing_period(n_core_dot);
            if n_lead.is_empty() {
                if let (Some((neg_m, int_m, frac_m)), Some(exp_spoken)) =
                    (parse_signed_number(core), try_expand_power_of_ten(n_core))
                {
                    let mantissa = fr_decimal_to_words(neg_m, int_m, &frac_m);
                    if n_dot.is_empty() && n_trail.is_empty() && i + 3 < n {
                        let (ul, uc_dot, ut) = split_outer_punct(&tokens[i + 3]);
                        let (uc, ud) = strip_trailing_period(uc_dot);
                        if ul.is_empty() {
                            if let Some((_, pl)) = lookup_unit(uc) {
                                out.push(format!(
                                    "{lead}{mantissa} fois {exp_spoken} {pl}{ud}{ut}"
                                ));
                                i += 4;
                                continue;
                            }
                        }
                    }
                    out.push(format!(
                        "{lead}{mantissa} fois {exp_spoken}{n_dot}{n_trail}"
                    ));
                    i += 3;
                    continue;
                }
            }
        }

        // 4. Single-token scientific notation (`10^6`, `10^-9`, `2,5×10^8`, `2.5e-6`) (+ optional following unit)
        if let Some(sci) = try_expand_scientific_notation(core) {
            if dot.is_empty() && trail.is_empty() && i + 1 < n {
                let (ul, uc_dot, ut) = split_outer_punct(&tokens[i + 1]);
                let (uc, ud) = strip_trailing_period(uc_dot);
                if ul.is_empty() {
                    if let Some((_, pl)) = lookup_unit(uc) {
                        out.push(format!("{lead}{sci} {pl}{ud}{ut}"));
                        i += 2;
                        continue;
                    }
                }
            }
            out.push(format!("{lead}{sci}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 5. French enumeration `1°` / `2°` / `3°` (Verne: `1° que`, `2° Erreurs`) vs coordinate `27° 7'`
        if matches!(core, "1°" | "2°" | "3°" | "4°") && dot.is_empty() {
            let next_is_coord = i + 1 < n
                && (tokens[i + 1].contains('\'')
                    || tokens[i + 1].contains('′')
                    || tokens[i + 1].starts_with("C")
                    || tokens[i + 1].starts_with("F")
                    || tokens[i + 1].to_lowercase().starts_with("degr")
                    || tokens[i + 1].to_lowercase().starts_with("au-"));
            if !next_is_coord {
                let enum_w = match core {
                    "1°" => "primo,",
                    "2°" => "secundo,",
                    "3°" => "tertio,",
                    _ => "quarto,",
                };
                out.push(format!("{lead}{enum_w}{trail}"));
                i += 1;
                continue;
            }
        }

        // 6. Multi-token time expressions (`10 h 46 min 40 s`, `10 h 46`, `6 h`)
        if dot.is_empty() && trail.is_empty() && i + 1 < n {
            if let Some((false, hh, frac)) = parse_signed_number(core) {
                if frac.is_empty() && hh <= 24 {
                    let next_raw = tokens[i + 1].as_str();
                    let (nl, nc_dot, nt) = split_outer_punct(next_raw);
                    let (nc, nd) = strip_trailing_period(nc_dot);
                    if nl.is_empty() && matches!(nc, "h" | "H") {
                        let h_str = match hh {
                            0 => "minuit".to_string(),
                            1 => "une heure".to_string(),
                            _ => format!("{} heures", fr_int_to_words(hh)),
                        };
                        // Check optional minutes (`10 h 46` or `10 h 46 min 40 s`)
                        if nt.is_empty() && (nd.is_empty() || nc_dot == "h.") && i + 2 < n {
                            let (ml, mc_dot, mt) = split_outer_punct(&tokens[i + 2]);
                            let (mc, md) = strip_trailing_period(mc_dot);
                            if ml.is_empty() {
                                if let Some((false, mm, mfrac)) = parse_signed_number(mc) {
                                    if mfrac.is_empty() && mm < 60 {
                                        // Check optional `min`/`m` + `ss s`
                                        let mut consumed = 3usize;
                                        let mut phrase =
                                            format!("{lead}{h_str} {}", fr_int_to_words(mm));
                                        let mut end_punct = format!("{md}{mt}");
                                        if mt.is_empty() && i + 3 < n {
                                            let (ul, uc_dot, ut) =
                                                split_outer_punct(&tokens[i + 3]);
                                            let (uc, ud) = strip_trailing_period(uc_dot);
                                            if ul.is_empty() && matches!(uc, "min" | "m") {
                                                phrase.push_str(if mm >= 2 {
                                                    " minutes"
                                                } else {
                                                    " minute"
                                                });
                                                consumed = 4;
                                                end_punct = format!("{ud}{ut}");
                                                if ut.is_empty() && i + 5 < n {
                                                    let (sl, sc_dot, st) =
                                                        split_outer_punct(&tokens[i + 4]);
                                                    let (sc, _) = strip_trailing_period(sc_dot);
                                                    let (sul, suc_dot, sut) =
                                                        split_outer_punct(&tokens[i + 5]);
                                                    let (suc, sud) = strip_trailing_period(suc_dot);
                                                    if sl.is_empty()
                                                        && sul.is_empty()
                                                        && matches!(suc, "s" | "sec")
                                                    {
                                                        if let Some((false, ss, sfrac)) =
                                                            parse_signed_number(sc)
                                                        {
                                                            if sfrac.is_empty()
                                                                && ss < 60
                                                                && st.is_empty()
                                                            {
                                                                let sw = fr_int_to_words(ss);
                                                                let su = if ss >= 2 {
                                                                    "secondes"
                                                                } else {
                                                                    "seconde"
                                                                };
                                                                phrase.push_str(&format!(
                                                                    " {sw} {su}"
                                                                ));
                                                                consumed = 6;
                                                                end_punct = format!("{sud}{sut}");
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        out.push(format!("{phrase}{end_punct}"));
                                        i += consumed;
                                        continue;
                                    }
                                }
                            }
                        }
                        out.push(format!("{lead}{h_str}{nd}{nt}"));
                        i += 2;
                        continue;
                    }
                }
            }
        }

        // 7. Single-token time (`14h30`, `6h15`, `8h`)
        if let Some(tm) = try_expand_time_token(core) {
            out.push(format!("{lead}{tm}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 8. Roman ordinals (`XIXe`, `XVIIe`, `Ier`, `IIème`)
        if let Some(r_ord) = try_expand_roman_ordinal(core) {
            out.push(format!("{lead}{r_ord}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 9. Contextual Roman cardinals (`Chapitre XIV`, `Louis XIV`, `Livre II`)
        if i > 0 && is_roman_context_prefix(&tokens[i - 1]) {
            if let Some(rv) = parse_roman_numeral(core) {
                out.push(format!("{lead}{}{dot}{trail}", fr_int_to_words(rv)));
                i += 1;
                continue;
            }
        }

        // 10. Numeric ordinals (`1er`, `1re`, `2e`, `3ème`)
        if let Some(ord) = try_expand_numeric_ordinal(core) {
            out.push(format!("{lead}{ord}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 11. Fractions (`1/2`, `3/4`, `2/3`)
        if let Some(frac_w) = try_expand_fraction(core) {
            out.push(format!("{lead}{frac_w}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 12. Coordinate arc-seconds (`27° 7' 30"`) before stripping `"` as closing quote,
        //     and number + attached unit/symbol (`27°C`, `40%`, `2.54cm`, `27°`, `7'`, `2gr`).
        if let Some(after_quote) = trail.strip_prefix('"') {
            let prev_is_coord = out
                .last()
                .is_some_and(|p| p.contains("minute") || p.contains("degré"));
            if prev_is_coord && dot.is_empty() {
                if let Some((false, sec_v, frac)) = parse_signed_number(core) {
                    if frac.is_empty() && sec_v < 60 {
                        let sw = fr_int_to_words(sec_v);
                        let su = if sec_v >= 2 { "secondes" } else { "seconde" };
                        out.push(format!("{lead}{sw} {su}{after_quote}"));
                        i += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(attached) = try_expand_attached_number_unit(core) {
            out.push(format!("{lead}{attached}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 13. Number followed by separate unit/symbol token (`4 km`, `40 %`, `-273,15 °C`, `3,14 km/s`, `1609 m`)
        if dot.is_empty() && trail.is_empty() {
            if let Some((neg, int_v, frac)) = parse_signed_number(core) {
                let num_words = fr_decimal_to_words(neg, int_v, &frac);
                let plural = is_plural_quantity(int_v, &frac);
                if i + 1 < n {
                    let (ul, uc_dot, ut) = split_outer_punct(&tokens[i + 1]);
                    let (uc, ud) = strip_trailing_period(uc_dot);
                    if ul.is_empty() {
                        // Special unit symbols separated by space
                        let special = match uc {
                            "%" => Some("pour cent"),
                            "‰" => Some("pour mille"),
                            "°C" => Some(if plural {
                                "degrés Celsius"
                            } else {
                                "degré Celsius"
                            }),
                            "°F" => Some(if plural {
                                "degrés Fahrenheit"
                            } else {
                                "degré Fahrenheit"
                            }),
                            "°" => Some(if plural { "degrés" } else { "degré" }),
                            "€" => Some(if plural { "euros" } else { "euro" }),
                            "$" => Some(if plural { "dollars" } else { "dollar" }),
                            "£" => Some(if plural { "livres" } else { "livre" }),
                            _ => None,
                        };
                        if let Some(sp) = special {
                            out.push(format!("{lead}{num_words} {sp}{ud}{ut}"));
                            i += 2;
                            continue;
                        }
                        if let Some((sg, pl)) = lookup_unit(uc) {
                            let u = if plural { pl } else { sg };
                            // Preserve trailing sentence dot if unit had period (e.g. `"4 km."`),
                            // except unit-only abbreviation dot like `"mm."` mid-sentence.
                            out.push(format!("{lead}{num_words} {u}{ud}{ut}"));
                            i += 2;
                            continue;
                        }
                    }
                }
                out.push(format!("{lead}{num_words}"));
                i += 1;
                continue;
            }
        }

        // 14. Number with trailing punctuation (`1865.`, `4,`, `1000!`)
        if let Some((neg, int_v, frac)) = parse_signed_number(core) {
            let num_words = fr_decimal_to_words(neg, int_v, &frac);
            out.push(format!("{lead}{num_words}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 15. Hard Sci-Fi dimensions, manifolds, algebra, elided digits, and astro designations:
        //     `3D`/`5D`, `2-sphère`/`3-sphère`, `n+1`, `d’1`, `G–1`/`G–1a`/`K5`/`B1534+12`, `A,25`.
        if let Some(exp) = try_expand_hard_sf_token(core) {
            out.push(format!("{lead}{exp}{dot}{trail}"));
            i += 1;
            continue;
        }

        // 16. Spelled French/Sci-Fi initialisms (`TUC` -> `té u cé`, `TSC` -> `té èsse cé`,
        //     `CPU` -> `cé pé u`, `SNCF`, plus unknown all-consonant 2..=5 letter ALL-CAPS
        //     initialisms), while preserving pronounceable acronyms (`NASA`, `SETI`, `OTAN`, `OVNI`)
        //     and native well-formed `ADN`.
        if let Some(spelled) = try_expand_french_initialism(core) {
            out.push(format!("{lead}{spelled}{dot}{trail}"));
            i += 1;
            continue;
        }

        // Default: keep token verbatim
        out.push(tok.clone());
        i += 1;
    }

    out.join(" ")
}

fn fr_letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'A' => "a",
        'B' => "bé",
        'C' => "cé",
        'D' => "dé",
        'E' => "eu",
        'F' => "èf",
        'G' => "gé",
        'H' => "ache",
        'I' => "i",
        'J' => "ji",
        'K' => "ka",
        'L' => "èle",
        'M' => "ème",
        'N' => "ène",
        'O' => "o",
        'P' => "pé",
        'Q' => "ku",
        'R' => "ère",
        'S' => "èsse",
        'T' => "té",
        'U' => "u",
        'V' => "vé",
        'W' => "double vé",
        'X' => "iks",
        'Y' => "i grec",
        'Z' => "zède",
        _ => return None,
    })
}

/// Spell an uppercase ASCII initialism into unambiguous French phonetic letter names.
pub fn fr_spell_initialism(token: &str) -> Option<String> {
    let mut parts = Vec::with_capacity(token.len());
    for ch in token.chars() {
        parts.push(fr_letter_name(ch)?);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

fn try_expand_french_initialism(core: &str) -> Option<String> {
    let len = core.len();
    if !(2..=5).contains(&len) || !core.bytes().all(|b| b.is_ascii_uppercase()) {
        return None;
    }
    // Never expand pronounceable acronyms, titles, Roman numerals, or `ADN` (native in French TTS)
    if matches!(
        core,
        "NASA"
            | "SETI"
            | "OTAN"
            | "OVNI"
            | "ADN"
            | "RAM"
            | "ROM"
            | "LED"
            | "OLED"
            | "LASER"
            | "RADAR"
            | "SONAR"
            | "SIDA"
            | "CERN"
            | "JSON"
            | "WIFI"
            | "SIM"
            | "PIN"
            | "FIN"
            | "NOTE"
            | "TOME"
            | "LIVRE"
            | "MM"
            | "DR"
            | "PR"
            | "ST"
            | "MME"
            | "MLLE"
    ) || parse_roman_numeral(core).is_some()
    {
        return None;
    }

    let is_known_initialism = matches!(
        core,
        "TUC"
            | "TSC"
            | "UTC"
            | "GMT"
            | "GPS"
            | "USB"
            | "HDMI"
            | "HTTP"
            | "HTTPS"
            | "HTML"
            | "SQL"
            | "API"
            | "SSH"
            | "VPN"
            | "DNS"
            | "TCP"
            | "UDP"
            | "FTP"
            | "PDF"
            | "CSV"
            | "XML"
            | "CPU"
            | "GPU"
            | "TPU"
            | "NPU"
            | "SSD"
            | "HDD"
            | "LCD"
            | "CRT"
            | "VHS"
            | "DVD"
            | "CD"
            | "TV"
            | "FM"
            | "AM"
            | "HF"
            | "VHF"
            | "UHF"
            | "SHF"
            | "EMP"
            | "IEM"
            | "IRM"
            | "ECG"
            | "EEG"
            | "ARN"
            | "OGM"
            | "UV"
            | "IR"
            | "SNCF"
            | "RATP"
            | "CNRS"
            | "ESA"
            | "FBI"
            | "CIA"
            | "NSA"
            | "KGB"
            | "ONU"
            | "UE"
            | "USA"
            | "URSS"
            | "PDG"
            | "DRH"
            | "PME"
            | "TVA"
            | "PIB"
            | "HLM"
            | "TGV"
            | "TER"
            | "RER"
            | "BTP"
            | "EDF"
            | "GDF"
            | "IST"
            | "VIH"
            | "ORL"
            | "SOS"
            | "QCM"
            | "CV"
            | "BD"
            | "SF"
            | "IA"
            | "VR"
            | "AR"
            | "XR"
            | "AI"
            | "ML"
            | "LLM"
            | "TTS"
            | "ASR"
            | "NLP"
            | "RGB"
            | "CMJN"
            | "FPS"
            | "DPI"
            | "BPM"
            | "RPM"
            | "OCR"
            | "TNT"
            | "PVC"
    );

    let has_vowel = core
        .bytes()
        .any(|b| matches!(b, b'A' | b'E' | b'I' | b'O' | b'U' | b'Y'));
    if is_known_initialism || !has_vowel {
        return fr_spell_initialism(core);
    }
    None
}

/// Optional per-book phonetic pronunciation glossary (`pronunciation.json`) applied right before
/// TTS rendering so canonical literary spelling stays untouched in `dag.json` and `CastBible`
/// while Hard Sci-Fi neologisms and proper nouns are pronounced cleanly.
#[derive(Debug, Clone, Default)]
pub struct PronunciationGlossary {
    /// `(source_term, phonetic_replacement)` pairs sorted longest-key-first.
    entries: Vec<(String, String)>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawGlossaryFile {
    Wrapped { entries: BTreeMap<String, String> },
    Flat(BTreeMap<String, String>),
}

impl PronunciationGlossary {
    /// Build a glossary from an in-memory map of `term -> phonetic_spelling`.
    pub fn from_map(map: BTreeMap<String, String>) -> Self {
        let mut entries: Vec<(String, String)> = map
            .into_iter()
            .filter(|(k, v)| !k.trim().is_empty() && !k.starts_with('_') && !v.trim().is_empty())
            .collect();
        entries.sort_by(|a, b| {
            b.0.chars()
                .count()
                .cmp(&a.0.chars().count())
                .then_with(|| a.0.cmp(&b.0))
        });
        Self { entries }
    }

    /// Parse a JSON glossary (either flat `{"Xylar": "Ksilare"}` or `{"entries": {...}}`).
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let cleaned = raw.trim_start_matches('\u{FEFF}');
        let parsed: RawGlossaryFile =
            serde_json::from_str(cleaned).context("Failed to parse pronunciation glossary JSON")?;
        let map = match parsed {
            RawGlossaryFile::Wrapped { entries } => entries,
            RawGlossaryFile::Flat(m) => m,
        };
        Ok(Self::from_map(map))
    }

    /// Load a pronunciation glossary from a JSON file on disk.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read pronunciation glossary {}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Apply word-boundary-aware glossary replacements in a single left-to-right pass, preserving
    /// sentence/title capitalization automatically (`"citadelle" -> "citadèle"` turns `"Citadelle"`
    /// into `"Citadèle"` without matching inside longer words).
    pub fn apply(&self, text: &str) -> (String, usize) {
        if self.entries.is_empty() || text.is_empty() {
            return (text.to_string(), 0);
        }
        let text_chars: Vec<char> = text.chars().collect();
        let text_lower: Vec<char> = text_chars
            .iter()
            .map(|c| c.to_lowercase().next().unwrap_or(*c))
            .collect();
        let compiled: Vec<(Vec<char>, &str)> = self
            .entries
            .iter()
            .map(|(k, v)| {
                let kl: Vec<char> = k
                    .chars()
                    .map(|c| c.to_lowercase().next().unwrap_or(c))
                    .collect();
                (kl, v.as_str())
            })
            .collect();

        let n = text_chars.len();
        let mut out = String::with_capacity(text.len() + 32);
        let mut i = 0usize;
        let mut replaced = 0usize;

        while i < n {
            let left_ok = i == 0 || !text_chars[i - 1].is_alphabetic();
            let mut matched = false;
            if left_ok {
                for (kl, repl) in &compiled {
                    let klen = kl.len();
                    if klen == 0 || i + klen > n {
                        continue;
                    }
                    let right_ok = i + klen == n || !text_chars[i + klen].is_alphabetic();
                    if !right_ok {
                        continue;
                    }
                    if text_lower[i..i + klen] == kl[..] {
                        let orig = &text_chars[i..i + klen];
                        let first_upper = orig.first().is_some_and(|c| c.is_uppercase());
                        let first_lower = orig.first().is_some_and(|c| c.is_lowercase());
                        let all_upper = orig.len() >= 2 && orig.iter().all(|c| !c.is_lowercase());

                        if all_upper {
                            if repl.chars().any(|c| c.is_lowercase()) {
                                out.push_str(&repl.to_uppercase());
                            } else {
                                out.push_str(repl);
                            }
                        } else if first_upper {
                            let mut rc = repl.chars();
                            if let Some(first) = rc.next() {
                                for uc in first.to_uppercase() {
                                    out.push(uc);
                                }
                                out.push_str(rc.as_str());
                            }
                        } else if first_lower {
                            let mut rc = repl.chars();
                            if let Some(first) = rc.next() {
                                for lc in first.to_lowercase() {
                                    out.push(lc);
                                }
                                out.push_str(rc.as_str());
                            }
                        } else {
                            out.push_str(repl);
                        }
                        i += klen;
                        replaced += 1;
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                out.push(text_chars[i]);
                i += 1;
            }
        }
        (out, replaced)
    }
}

fn preprocess_epub_glues_and_clocks(s: &str) -> String {
    // 1. Strip parenthesized footnote numbers glued after punctuation (`gestalt.(1)` -> `gestalt.`)
    //    or glued before an uppercase letter (`(2)La` -> `La`), and add space for `1983.(Non`.
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let mut step1 = String::with_capacity(s.len() + 32);
    let mut i = 0usize;
    while i < len {
        // Glued `.(Non` -> `. (Non` (unless followed by `digits)` which is a footnote stripped below)
        if chars[i] == '.' && i + 1 < len && chars[i + 1] == '(' {
            // Check if `(` starts a footnote `(digits)`
            let mut j = i + 2;
            while j < len && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && j < len && chars[j] == ')' {
                step1.push('.');
                i = j + 1;
                continue;
            }
            step1.push_str(". (");
            i += 2;
            continue;
        }
        // Glued `(digits)Upper` -> `Upper`
        if chars[i] == '(' && i + 2 < len && chars[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < len && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j < len && chars[j] == ')' && j + 1 < len && chars[j + 1].is_uppercase() {
                i = j + 1;
                continue;
            }
        }
        // Glued `1erjanvier` / `1reclasse` -> `1er janvier` / `1re classe`
        if chars[i] == '1'
            && i + 3 < len
            && ((chars[i + 1] == 'e' && chars[i + 2] == 'r')
                || (chars[i + 1] == 'r' && chars[i + 2] == 'e'))
            && chars[i + 3].is_lowercase()
            && (i == 0 || !chars[i - 1].is_alphanumeric())
        {
            step1.push(chars[i]);
            step1.push(chars[i + 1]);
            step1.push(chars[i + 2]);
            step1.push(' ');
            i += 3;
            continue;
        }
        step1.push(chars[i]);
        i += 1;
    }

    // 2. Expand digital timestamps with or without French spaces around colons:
    //    `11 : 03 : 17.154`, `11:03:17.154`, `14:30:05`, `08 : 15`, and compact `:10.390` / `:49`.
    let c2: Vec<char> = step1.chars().collect();
    let n2 = c2.len();
    let mut out = String::with_capacity(step1.len() + 64);
    let mut k = 0usize;
    while k < n2 {
        // Case A: `HH : MM (: SS(.mmm)?)?`
        if c2[k].is_ascii_digit() && (k == 0 || !c2[k - 1].is_alphanumeric()) {
            let mut p = k;
            while p < n2 && c2[p].is_ascii_digit() && p - k < 2 {
                p += 1;
            }
            let hh_str: String = c2[k..p].iter().collect();
            let mut q = p;
            while q < n2 && c2[q] == ' ' {
                q += 1;
            }
            if q < n2 && c2[q] == ':' {
                let mut r = q + 1;
                while r < n2 && c2[r] == ' ' {
                    r += 1;
                }
                if r + 2 <= n2
                    && c2[r].is_ascii_digit()
                    && c2[r + 1].is_ascii_digit()
                    && (r + 2 == n2 || !c2[r + 2].is_ascii_digit())
                {
                    let mm_str: String = c2[r..r + 2].iter().collect();
                    if let (Ok(hh), Ok(mm)) = (hh_str.parse::<u64>(), mm_str.parse::<u64>()) {
                        if hh <= 24 && mm < 60 {
                            let mut end = r + 2;
                            let mut sec_part: Option<(u64, String)> = None;
                            // Optional `: SS(.mmm)?`
                            let mut s_scan = end;
                            while s_scan < n2 && c2[s_scan] == ' ' {
                                s_scan += 1;
                            }
                            if s_scan < n2 && c2[s_scan] == ':' {
                                let mut s_dig = s_scan + 1;
                                while s_dig < n2 && c2[s_dig] == ' ' {
                                    s_dig += 1;
                                }
                                if s_dig + 2 <= n2
                                    && c2[s_dig].is_ascii_digit()
                                    && c2[s_dig + 1].is_ascii_digit()
                                    && (s_dig + 2 == n2 || !c2[s_dig + 2].is_ascii_digit())
                                {
                                    let ss_str: String = c2[s_dig..s_dig + 2].iter().collect();
                                    if let Ok(ss) = ss_str.parse::<u64>() {
                                        if ss < 60 {
                                            end = s_dig + 2;
                                            let mut frac = String::new();
                                            if end + 1 < n2
                                                && matches!(c2[end], '.' | ',')
                                                && c2[end + 1].is_ascii_digit()
                                            {
                                                let mut f_end = end + 1;
                                                while f_end < n2 && c2[f_end].is_ascii_digit() {
                                                    frac.push(c2[f_end]);
                                                    f_end += 1;
                                                }
                                                end = f_end;
                                            }
                                            sec_part = Some((ss, frac));
                                        }
                                    }
                                }
                            }
                            let has_space_around_colon = (q > p) || (r > q + 1);
                            let prev_raw_low: String = out
                                .split_whitespace()
                                .next_back()
                                .unwrap_or("")
                                .trim_matches(|c: char| !c.is_alphabetic())
                                .to_lowercase();
                            let prev_word_low = prev_raw_low
                                .strip_prefix("l'")
                                .or_else(|| prev_raw_low.strip_prefix("l’"))
                                .or_else(|| prev_raw_low.strip_prefix("d'"))
                                .or_else(|| prev_raw_low.strip_prefix("d’"))
                                .unwrap_or(&prev_raw_low);
                            let ratio_or_section_ctx = matches!(
                                prev_word_low,
                                "chapitre"
                                    | "tome"
                                    | "livre"
                                    | "partie"
                                    | "article"
                                    | "section"
                                    | "numéro"
                                    | "échelle"
                                    | "rapport"
                                    | "ratio"
                                    | "proportion"
                                    | "score"
                            );
                            // Fix HIGH-11: Only expand `HH : MM` with French spaces around `:` when
                            // it has a 3rd seconds segment (`HH : MM : SS`) OR is a tight `HH:MM`
                            // digital clock (not preceded by chapter/ratio context like `Chapitre 1 : 20 ans`
                            // or `échelle 1:50`).
                            let allow_clock = sec_part.is_some()
                                || (!has_space_around_colon
                                    && !ratio_or_section_ctx
                                    && (hh_str.len() == 2 || hh >= 2 || mm == 0));
                            if !allow_clock {
                                out.push(c2[k]);
                                k += 1;
                                continue;
                            }
                            let h_txt = match hh {
                                0 => "zéro heure".to_string(),
                                1 => "une heure".to_string(),
                                _ => format!("{} heures", fr_int_to_words(hh)),
                            };
                            if let Some((ss, frac)) = sec_part {
                                let m_txt = if mm == 1 {
                                    "une minute".to_string()
                                } else {
                                    format!("{} minutes", fr_int_to_words(mm))
                                };
                                let s_words = fr_decimal_to_words(false, ss, &frac);
                                let s_unit = if ss >= 2 || !frac.is_empty() {
                                    "secondes"
                                } else {
                                    "seconde"
                                };
                                out.push_str(&format!("{h_txt} {m_txt} {s_words} {s_unit}"));
                            } else if mm == 0 {
                                out.push_str(&h_txt);
                            } else {
                                out.push_str(&format!("{h_txt} {}", fr_int_to_words(mm)));
                            }
                            k = end;
                            continue;
                        }
                    }
                }
            }
        }
        // Case B: compact standalone `:SS` or `:SS.mmm` (`:10.390`, `:49`) preceded by whitespace/start
        if c2[k] == ':'
            && (k == 0 || c2[k - 1].is_whitespace())
            && k + 2 < n2
            && c2[k + 1].is_ascii_digit()
            && c2[k + 2].is_ascii_digit()
            && (k + 3 == n2 || !c2[k + 3].is_ascii_digit())
        {
            let ss_str: String = c2[k + 1..k + 3].iter().collect();
            if let Ok(ss) = ss_str.parse::<u64>() {
                if ss < 60 {
                    let mut end = k + 3;
                    let mut frac = String::new();
                    if end + 1 < n2 && matches!(c2[end], '.' | ',') && c2[end + 1].is_ascii_digit()
                    {
                        let mut f_end = end + 1;
                        while f_end < n2 && c2[f_end].is_ascii_digit() {
                            frac.push(c2[f_end]);
                            f_end += 1;
                        }
                        end = f_end;
                    }
                    let s_words = fr_decimal_to_words(false, ss, &frac);
                    let s_unit = if ss >= 2 || !frac.is_empty() {
                        "secondes"
                    } else {
                        "seconde"
                    };
                    out.push_str(&format!("{s_words} {s_unit}"));
                    k = end;
                    continue;
                }
            }
        }
        out.push(c2[k]);
        k += 1;
    }
    out
}

fn try_expand_hard_sf_token(core: &str) -> Option<String> {
    if !core.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }

    // 1. French elision prefix glued to a number (`d’1`, `d'1`, `l’1`, `qu’2`, `d’50`)
    for pref in [
        "d’", "d'", "l’", "l'", "qu’", "qu'", "n’", "n'", "s’", "s'", "j’", "j'",
    ] {
        if let Some(rest) = core.strip_prefix(pref) {
            if let Some((neg, int_v, frac)) = parse_signed_number(rest) {
                return Some(format!("{pref}{}", fr_decimal_to_words(neg, int_v, &frac)));
            }
        }
    }

    // 2. Signed explicit `+N` (`+1` in `"5 +1"`)
    if let Some(rest) = core.strip_prefix('+') {
        if let Some((false, int_v, frac)) = parse_signed_number(rest) {
            return Some(format!("plus {}", fr_decimal_to_words(false, int_v, &frac)));
        }
    }

    // 3. Dimensional shorthand (`2D`, `3D`, `4D`, `5D`, ..., `26D`)
    if let Some(num_s) = core.strip_suffix('D') {
        if !num_s.is_empty() && num_s.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(d) = num_s.parse::<u64>() {
                if (1..=26).contains(&d) {
                    return Some(format!("{} D", fr_int_to_words(d)));
                }
            }
        }
    }

    // 4. Manifold / geometry prefix (`2-sphère`, `3-sphère`, `4-vecteur`, `6-variété`, `3-tore`)
    if let Some((lhs, rhs)) = core.split_once('-') {
        if !lhs.is_empty()
            && lhs.chars().all(|c| c.is_ascii_digit())
            && rhs.chars().count() >= 3
            && rhs.chars().all(|c| c.is_alphabetic() || c == '-')
        {
            if let Ok(n) = lhs.parse::<u64>() {
                return Some(format!("{}-{rhs}", fr_int_to_words(n)));
            }
        }
    }

    // 5. Simple algebraic sum (`n+1`, `k+2`, `5+1`)
    if let Some((lhs, rhs)) = core.split_once('+') {
        if !lhs.is_empty() && !rhs.is_empty() && rhs.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(r_val) = rhs.parse::<u64>() {
                if lhs.chars().count() <= 2 && lhs.chars().all(|c| c.is_alphabetic()) {
                    return Some(format!("{lhs} plus {}", fr_int_to_words(r_val)));
                }
                if lhs.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(l_val) = lhs.parse::<u64>() {
                        return Some(format!(
                            "{} plus {}",
                            fr_int_to_words(l_val),
                            fr_int_to_words(r_val)
                        ));
                    }
                }
                // Astronomical pulsar / catalog code (`B1534+12`)
                let mut l_chars = lhs.chars();
                if let Some(first) = l_chars.next() {
                    let dig: String = l_chars.collect();
                    if first.is_ascii_uppercase()
                        && !dig.is_empty()
                        && dig.chars().all(|c| c.is_ascii_digit())
                    {
                        if let Ok(l_val) = dig.parse::<u64>() {
                            return Some(format!(
                                "{first} {} plus {}",
                                fr_int_to_words(l_val),
                                fr_int_to_words(r_val)
                            ));
                        }
                    }
                }
            }
        }
    }

    // 6. Catalog / spectral / star designations (`G–1`, `G–1a`, `G–1b`, `K5`, `M31`, `C-14`, `A,25`)
    let mut cs = core.chars();
    if let Some(first) = cs.next() {
        if first.is_ascii_uppercase() {
            let rest: String = cs.collect();
            if let Some(after_comma) = rest.strip_prefix(',') {
                if !after_comma.is_empty() && after_comma.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(v) = after_comma.parse::<u64>() {
                        return Some(format!("{first}, {}", fr_int_to_words(v)));
                    }
                }
            }
            let body = rest
                .strip_prefix('–')
                .or_else(|| rest.strip_prefix('—'))
                .or_else(|| rest.strip_prefix('-'))
                .unwrap_or(&rest);
            if !body.is_empty() {
                let dig_len = body.chars().take_while(|c| c.is_ascii_digit()).count();
                if dig_len > 0 && dig_len <= 6 {
                    let (dig_part, suffix) = body.split_at(dig_len);
                    if suffix.is_empty()
                        || (suffix.len() == 1 && suffix.chars().all(|c| c.is_ascii_alphabetic()))
                    {
                        if let Ok(v) = dig_part.parse::<u64>() {
                            if suffix.is_empty() {
                                return Some(format!("{first} {}", fr_int_to_words(v)));
                            } else {
                                return Some(format!("{first} {} {suffix}", fr_int_to_words(v)));
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

fn strip_numeric_bracket_footnotes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(close_rel) = s[i + 1..].find(']') {
                let inner = &s[i + 1..i + 1 + close_rel];
                if !inner.is_empty() && inner.chars().all(|c| c.is_ascii_digit()) {
                    i += close_rel + 2;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Audit any French text (chapter or full book) by running [`normalize_fr_for_tts`] and collecting
/// every remaining digit token, scientific symbol, abbreviation-like token, and uppercase acronym.
pub fn scan_french_tts_hazards(raw: &str) -> NormalizationAuditReport {
    let normalized = normalize_fr_for_tts(raw);
    let mut report = NormalizationAuditReport {
        input_chars: raw.chars().count(),
        output_chars: normalized.chars().count(),
        ..NormalizationAuditReport::default()
    };

    for tok in normalized.split_whitespace() {
        if tok.chars().any(|c| c.is_ascii_digit()) {
            *report
                .residual_digit_tokens
                .entry(tok.to_string())
                .or_insert(0) += 1;
        }
        for ch in tok.chars() {
            if matches!(
                ch,
                '°' | '%'
                    | '‰'
                    | '×'
                    | '±'
                    | '≈'
                    | '≠'
                    | '≤'
                    | '≥'
                    | '∞'
                    | '§'
                    | 'µ'
                    | 'Ω'
                    | '²'
                    | '³'
                    | '^'
            ) {
                *report
                    .residual_symbol_counts
                    .entry(ch.to_string())
                    .or_insert(0) += 1;
            }
        }
        let clean = tok.trim_matches(|c: char| !c.is_alphabetic());
        if clean.chars().count() >= 2
            && clean.chars().count() <= 8
            && clean.chars().all(|c| c.is_uppercase())
            && !matches!(
                clean,
                "CHAPITRE"
                    | "LIVRE"
                    | "TOME"
                    | "PARTIE"
                    | "FIN"
                    | "NOTE"
                    | "LA"
                    | "LE"
                    | "LES"
                    | "DE"
                    | "DU"
                    | "UN"
                    | "UNE"
            )
        {
            *report
                .acronyms_detected
                .entry(clean.to_string())
                .or_insert(0) += 1;
        }
        if tok.ends_with('.')
            && tok.len() <= 5
            && !tok.ends_with("...")
            && tok.chars().next().is_some_and(|c| c.is_alphabetic())
        {
            let stem = &tok[..tok.len() - 1];
            let stem_low = stem.to_lowercase();
            let is_common_fr_word = matches!(
                stem_low.as_str(),
                "a" | "ah"
                    | "air"
                    | "al"
                    | "an"
                    | "ans"
                    | "bas"
                    | "bon"
                    | "cas"
                    | "dis"
                    | "dit"
                    | "dix"
                    | "dos"
                    | "eau"
                    | "eh"
                    | "est"
                    | "eux"
                    | "fer"
                    | "fin"
                    | "gel"
                    | "ici"
                    | "iel"
                    | "il"
                    | "jeu"
                    | "lié"
                    | "lui"
                    | "lus"
                    | "là"
                    | "mal"
                    | "moi"
                    | "mot"
                    | "nom"
                    | "non"
                    | "nus"
                    | "oh"
                    | "or"
                    | "oui"
                    | "où"
                    | "pas"
                    | "peu"
                    | "pi"
                    | "pur"
                    | "rue"
                    | "sec"
                    | "si"
                    | "six"
                    | "soi"
                    | "sol"
                    | "sud"
                    | "sûr"
                    | "tau"
                    | "tel"
                    | "toi"
                    | "tus"
                    | "tut"
                    | "tôt"
                    | "un"
                    | "une"
                    | "va"
                    | "vas"
                    | "ver"
                    | "vie"
                    | "vif"
                    | "vu"
                    | "vue"
                    | "âge"
                    | "ça"
                    | "œil"
            );
            if !is_common_fr_word
                && stem.chars().count() <= 3
                && stem.chars().all(|c| c.is_alphabetic())
            {
                *report
                    .residual_abbrev_tokens
                    .entry(tok.to_string())
                    .or_insert(0) += 1;
            }
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_french_cardinals_and_ordinals_accurately() {
        assert_eq!(fr_int_to_words(0), "zéro");
        assert_eq!(fr_int_to_words(71), "soixante-et-onze");
        assert_eq!(fr_int_to_words(80), "quatre-vingts");
        assert_eq!(fr_int_to_words(81), "quatre-vingt-un");
        assert_eq!(fr_int_to_words(200), "deux cents");
        assert_eq!(fr_int_to_words(201), "deux cent un");
        assert_eq!(fr_int_to_words(1000), "mille");
        assert_eq!(fr_int_to_words(1865), "mille huit cent soixante-cinq");
        assert_eq!(
            fr_int_to_words(384_400),
            "trois cent quatre-vingt-quatre mille quatre cents"
        );
        assert_eq!(fr_int_to_words(2_000_000), "deux millions");
        assert_eq!(fr_ordinal_to_words(1, false), "premier");
        assert_eq!(fr_ordinal_to_words(1, true), "première");
        assert_eq!(fr_ordinal_to_words(19, false), "dix-neuvième");
        assert_eq!(fr_ordinal_to_words(5, false), "cinquième");
    }

    #[test]
    fn normalizes_jules_verne_scientific_and_editorial_motifs() {
        let s = "MM. Barbicane et Nicholl mesurèrent 27° 7' 30\" à 10 h 46 min 40 s : 1° que 2.54 cm et 1609 m diffèrent ; 2° au XIXe siècle, Chapitre XIV, p. 4 km.";
        let out = normalize_fr_for_tts(s);
        assert!(out.contains("Messieurs Barbicane"), "got: {out}");
        assert!(
            out.contains("vingt-sept degrés sept minutes trente secondes"),
            "got: {out}"
        );
        assert!(
            out.contains("dix heures quarante-six minutes quarante secondes"),
            "got: {out}"
        );
        assert!(out.contains("primo, que"), "got: {out}");
        assert!(
            out.contains("secundo, au dix-neuvième siècle"),
            "got: {out}"
        );
        assert!(out.contains("Chapitre quatorze"), "got: {out}");
        assert!(
            out.contains("deux virgule cinquante-quatre centimètres"),
            "got: {out}"
        );
        assert!(out.contains("mille six cent neuf mètres"), "got: {out}");
        assert!(out.contains("quatre kilomètres."), "got: {out}");
        assert_eq!(
            normalize_fr_for_tts("(environ 4 km)."),
            "(environ quatre kilomètres)."
        );
    }

    #[test]
    fn normalizes_modern_hard_sci_fi_physics_and_computing_notation() {
        let s = "Le capteur détecte 2,5×10^8 eV à -273,15 °C, soit 10⁻⁹ s et 40 % de CO₂ sur 3,14 km/s (12 000 Go/s, 14h30, 3/4 de la cible).";
        let out = normalize_fr_for_tts(s);
        assert!(
            out.contains("deux virgule cinq fois dix puissance huit électronvolts"),
            "got: {out}"
        );
        assert!(
            out.contains("moins deux cent soixante-treize virgule quinze degrés Celsius"),
            "got: {out}"
        );
        assert!(
            out.contains("dix puissance moins neuf secondes"),
            "got: {out}"
        );
        assert!(out.contains("quarante pour cent de C O deux"), "got: {out}");
        assert!(
            out.contains("trois virgule quatorze kilomètres par seconde"),
            "got: {out}"
        );
        assert!(
            out.contains("douze mille gigaoctets par seconde"),
            "got: {out}"
        );
        assert!(out.contains("quatorze heures trente"), "got: {out}");
        assert!(out.contains("trois quarts de la cible"), "got: {out}");
    }

    #[test]
    fn preserves_plain_french_prose_without_false_positives() {
        let s = "Il était seul sur la lande — un cylindre artificiel, mon cher !";
        assert_eq!(normalize_fr_for_tts(s), s);

        // Must NOT turn `Je`, `Le`, `De`, `Ce` into Roman ordinals!
        let s2 = "Je me demande ce que le Dr Martin a vu.";
        assert_eq!(
            normalize_fr_for_tts(s2),
            "Je me demande ce que le Docteur Martin a vu."
        );
    }

    #[test]
    fn hazard_scanner_counts_residuals_cleanly() {
        let rep =
            scan_french_tts_hazards("Le vaisseau NASA atteint 11,2 km/s avec 98 % d'oxygène O₂.");
        assert!(
            rep.residual_digit_tokens.is_empty(),
            "{:?}",
            rep.residual_digit_tokens
        );
        assert!(
            rep.residual_symbol_counts.is_empty(),
            "{:?}",
            rep.residual_symbol_counts
        );
        assert_eq!(rep.acronyms_detected.get("NASA"), Some(&1));
    }

    #[test]
    fn normalizes_trillions_clocks_dimensions_astro_and_epub_glues() {
        assert_eq!(
            fr_int_to_words(23_387_025_000_000),
            "vingt-trois mille trois cent quatre-vingt-sept milliards vingt-cinq millions"
        );
        let s = "Le 1erjanvier à 11 : 03 : 17.154 TUC, la sonde en 5D traversa une 3-sphère vers G–1a, K5 et B1534+12 en espace n+1 à d’1 unité près.(1) (2)En 1995.(Note : :10.390).";
        let out = normalize_fr_for_tts(s);
        assert!(out.contains("premier janvier"), "got: {out}");
        assert!(
            out.contains(
                "onze heures trois minutes dix-sept virgule cent cinquante-quatre secondes té u cé"
            ),
            "got: {out}"
        );
        assert!(out.contains("cinq D"), "got: {out}");
        assert!(out.contains("trois-sphère"), "got: {out}");
        assert!(out.contains("G un a"), "got: {out}");
        assert!(out.contains("K cinq"), "got: {out}");
        assert!(
            out.contains("B mille cinq cent trente-quatre plus douze"),
            "got: {out}"
        );
        assert!(out.contains("n plus un"), "got: {out}");
        assert!(out.contains("d’un unité"), "got: {out}");
        assert!(
            out.contains("près. En mille neuf cent quatre-vingt-quinze. (Note"),
            "got: {out}"
        );
        assert!(
            out.contains("dix virgule trois cent quatre-vingt-dix secondes"),
            "got: {out}"
        );
        let rep = scan_french_tts_hazards(s);
        assert!(
            rep.residual_digit_tokens.is_empty(),
            "unexpected residuals: {:?}",
            rep.residual_digit_tokens
        );
    }

    #[test]
    fn expands_french_initialisms_while_preserving_pronounceable_acronyms() {
        let s = "Horloge TSC et TUC sur CPU, IRM et SNCF, mais NASA, SETI, OTAN, OVNI et l’ADN restent intacts.";
        let out = normalize_fr_for_tts(s);
        assert!(out.contains("té èsse cé"), "got: {out}");
        assert!(out.contains("té u cé"), "got: {out}");
        assert!(out.contains("cé pé u"), "got: {out}");
        assert!(out.contains("i ère ème"), "got: {out}");
        assert!(out.contains("èsse ène cé èf"), "got: {out}");
        assert!(out.contains("NASA"), "got: {out}");
        assert!(out.contains("SETI"), "got: {out}");
        assert!(out.contains("OTAN"), "got: {out}");
        assert!(out.contains("OVNI"), "got: {out}");
        assert!(out.contains("l’ADN"), "got: {out}");
    }

    #[test]
    fn pronunciation_glossary_respects_word_boundaries_and_casing() {
        let json = r#"{
            "_comment": "Book phonetic overrides",
            "Koshira": "Kochira",
            "solis": "solisse",
            "VecteurX": "Vecteur iks",
            "zétavals": "zéta-val"
        }"#;
        let g = PronunciationGlossary::from_json_str(json).unwrap();
        assert_eq!(g.len(), 4);
        let (out, n) = g.apply(
            "Solis de Koshira : la solitude de la solis crée un vecteurx et le VecteurX, tous les zétavals.",
        );
        assert_eq!(n, 6);
        assert_eq!(
            out,
            "Solisse de Kochira : la solitude de la solisse crée un vecteur iks et le Vecteur iks, tous les zéta-val."
        );
    }

    #[test]
    fn normalizer_gates_spaced_colon_prose_expands_quarto_and_glossary_all_upper() {
        // HIGH-11 + rust-perf-reviewer #5: French spaced-colon prose & elided ratios must NOT turn into `heures`!
        let ch_line = normalize_fr_for_tts(
            "Chapitre 1 : 20 ans plus tard, à l'échelle 2:50 et à l’échelle 1:00, voir l'article 3:15.",
        );
        assert!(
            !ch_line.contains("heure"),
            "spaced colon / elided ratio must not become clock time: {ch_line}"
        );

        // `4°` editorial enumerator -> `quarto,`
        let q = normalize_fr_for_tts("4° que le cap reste stable.");
        assert!(q.contains("quarto,"), "expected quarto, got: {q}");

        // LOW-03: ALL_UPPER acronym/name preserves uppercase in PronunciationGlossary
        let g = PronunciationGlossary::from_json_str(r#"{"entries":{"Krel":"Krèle"}}"#).unwrap();
        let (out, n) = g.apply("KREL avance.");
        assert_eq!(n, 1);
        assert_eq!(out, "KRÈLE avance.");
    }
}
