//! Deterministic EN+FR literary narrative parser (Layer A, 0 LLM, <1 ms/chapter).
//!
//! Splits French literary turns into atomic `Dialogue`, `Attribution` (incises spoken by
//! the narrator), `InternalMonologue`, and `Narration` sub-segments, while cross-referencing
//! the aligned English text (`“...”` explicit quotes + English speech verbs) to disambiguate
//! speakers and addressees cleanly.

use audiobook_tts::SegmentKind;

use crate::schema::GenderHint;

/// French speech/thought verbs frequently used in inverted incises (`s'écria Ogilvy`, `fit-il`,
/// `demandai-je`, `répétai-je`, `demandèrent les hommes`).
const FR_SPEECH_VERBS: &[&str] = &[
    // dire
    "dit",
    "dis",
    "disais",
    "disait",
    "dirent",
    "disaient",
    // faire
    "fit",
    "fis",
    "faisais",
    "faisait",
    "firent",
    "faisaient",
    // demander
    "demanda",
    "demandai",
    "demandais",
    "demandait",
    "demandèrent",
    "demandaient",
    "demande",
    // répondre
    "répondit",
    "répondis",
    "répondais",
    "répondait",
    "répondirent",
    "répondaient",
    "répond",
    // crier / s'écrier
    "cria",
    "criai",
    "criais",
    "criait",
    "crièrent",
    "criaient",
    "crie",
    "s'écria",
    "s’écria",
    "s'écriait",
    "s’écriait",
    "s'écrièrent",
    "s’écrièrent",
    "s'écrie",
    "s’écrie",
    "m'écriai",
    "m’écriai",
    "écria",
    "écriai",
    "écrie",
    // murmurer / chuchoter / souffler
    "murmura",
    "murmurai",
    "murmurais",
    "murmurait",
    "murmurèrent",
    "murmure",
    "chuchota",
    "chuchotai",
    "chuchotait",
    "chuchote",
    "souffla",
    "soufflai",
    "soufflait",
    "souffle",
    // reprendre / ajouter / continuer / poursuivre
    "reprit",
    "repris",
    "reprenait",
    "reprirent",
    "reprend",
    "ajouta",
    "ajoutai",
    "ajoutais",
    "ajoutait",
    "ajoutèrent",
    "ajoute",
    "continua",
    "continuai",
    "continuait",
    "continue",
    "poursuivit",
    "poursuivis",
    "poursuivait",
    "poursuit",
    // interrompre / couper / lancer / hurler / grogner / remarquer / aboyer
    "interrompit",
    "interrompis",
    "interrompait",
    "interrompt",
    "coupa",
    "coupai",
    "coupe",
    "lança",
    "lançai",
    "lance",
    "hurla",
    "hurlai",
    "hurlait",
    "hurlèrent",
    "hurle",
    "grogna",
    "grognai",
    "grognait",
    "grogne",
    "grommela",
    "grommelai",
    "grommelait",
    "grommelle",
    "aboya",
    "aboie",
    "remarqua",
    "remarque",
    "observa",
    "observe",
    "risqua",
    "risque",
    "marmonna",
    "marmonne",
    "marmotte",
    "bredouilla",
    "bredouille",
    "maugréa",
    "maugrée",
    "opina",
    "opine",
    "confirma",
    "confirme",
    "ricana",
    "ricanait",
    "ricane",
    "soupira",
    "soupirai",
    "soupirait",
    "soupire",
    // expliquer / déclarer / annoncer / affirmer / insister / protester / objecter
    "expliqua",
    "expliquai",
    "expliquait",
    "explique",
    "déclara",
    "déclarai",
    "déclarait",
    "déclare",
    "annonça",
    "annonçai",
    "annonçait",
    "annonce",
    "affirma",
    "affirmai",
    "insista",
    "insistai",
    "insistait",
    "protesta",
    "protestai",
    "protestait",
    "objecta",
    "objectai",
    "observa",
    "observai",
    "remarqua",
    "remarquai",
    "nota",
    "constata",
    "avoua",
    "avouai",
    "reconnut",
    "reconnus",
    "confirma",
    "acquiesça",
    "acquiesçai",
    "acquiesçait",
    "promit",
    "jura",
    "jurai",
    // ordonner / supplier / implorer / appeler / interroger / répéter
    "ordonna",
    "ordonnai",
    "commanda",
    "supplia",
    "suppliai",
    "suppliait",
    "implora",
    "implorai",
    "implorait",
    "appela",
    "appelai",
    "appelait",
    "interpella",
    "questionna",
    "questionnai",
    "interrogea",
    "interrogeai",
    "plaisanta",
    "railla",
    "ironisa",
    "bégaya",
    "bégayai",
    "bégayait",
    "balbutia",
    "balbutiai",
    "balbutiait",
    "articula",
    "prononça",
    "répéta",
    "répétai",
    "répétais",
    "répétait",
    "répétèrent",
    "conclut",
    "conclus",
    "acheva",
    "achevai",
    "termina",
    "glissa",
    "lâcha",
    "hasarda",
    "hasardai",
    "risqua",
    "risquai",
    "suggéra",
    "suggérai",
    "répliqua",
    "répliquai",
    "rétorqua",
    "rétorquai",
    "riposta",
    "ripostai",
    "ripostait",
    "riposte",
    "tonna",
    "tonnai",
    "tonnait",
    "tonne",
    "persifla",
    "persiflai",
    "persiflait",
    "persifle",
    "susurra",
    "susurrai",
    "susurrait",
    "susurre",
    "chantonna",
    "chantonnait",
    "chantonne",
    "renchérit",
    "renchérissait",
    "héla",
    "hélai",
    "hélait",
    "hèle",
    "pesta",
    "pestai",
    "pestait",
    "peste",
    "clama",
    "clamai",
    "clamait",
    "clame",
    "vociféra",
    "vociférait",
    "vocifère",
    "bougonna",
    "bougonnait",
    "bougonne",
    "ronchonna",
    "ronchonnait",
    "ronchonne",
    "glapit",
    "glapissait",
    "s'esclaffa",
    "s’esclaffa",
    "gémis",
    "gémit",
    "sanglota",
    // colloquial / expressive verbs
    "brailla",
    "braillai",
    "braillait",
    "braille",
    "gueula",
    "gueulai",
    "gueulait",
    "gueule",
    "beugla",
    "beuglait",
    "beugle",
    "cracha",
    "crachai",
    "crachait",
    "crache",
    "siffla",
    "sifflai",
    "sifflait",
    "siffle",
    "couina",
    "couinai",
    "couinait",
    "couine",
    "gronda",
    "grondai",
    "grondait",
    "gronde",
    "bafouilla",
    "bafouillai",
    "bafouillait",
    "bafouille",
    "confia",
    "confiai",
    "confiait",
    "confie",
    "assura",
    "assurai",
    "assurait",
    "assure",
    "conclut",
    "concluait",
    "intervenait",
    "intervint",
    "intervient",
    "rugit",
    "rugis",
    "rugissait",
    "haleta",
    "haletai",
    "haletait",
    "halète",
    "croassa",
    "croassai",
    "croassait",
    "croasse",
    "hoqueta",
    "hoquetai",
    "hoquetait",
    "hoquette",
];

/// French speech past participles conjugated with `être` even without a reflexive clitic
/// (`est intervenu`, `est intervenue`, `sont intervenus`).
const FR_ETRE_SPEECH_PARTICIPLES: &[&str] = &["intervenu"];

/// French speech past participles used in compound-tense incises (`a braillé Marcus`,
/// `ai-je répondu`, `avait murmuré la femme`).
const FR_SPEECH_PAST_PARTICIPLES: &[&str] = &[
    "dit",
    "fait",
    "demandé",
    "répondu",
    "crié",
    "écrié",
    "murmuré",
    "chuchoté",
    "soufflé",
    "repris",
    "ajouté",
    "continué",
    "poursuivi",
    "interrompu",
    "coupé",
    "lancé",
    "hurlé",
    "grogné",
    "grommelé",
    "aboyé",
    "remarqué",
    "observé",
    "risqué",
    "marmonné",
    "marmotté",
    "bredouillé",
    "maugréé",
    "opiné",
    "confirmé",
    "ricané",
    "soupiré",
    "braillé",
    "gueulé",
    "beuglé",
    "craché",
    "sifflé",
    "exclamé",
    "expliqué",
    "déclaré",
    "annoncé",
    "affirmé",
    "insisté",
    "protesté",
    "objecté",
    "noté",
    "constaté",
    "avoué",
    "reconnu",
    "acquiescé",
    "promis",
    "juré",
    "ordonné",
    "commandé",
    "supplié",
    "imploré",
    "appelé",
    "interpellé",
    "questionné",
    "interrogé",
    "plaisanté",
    "raillé",
    "ironisé",
    "bégayé",
    "balbutié",
    "articulé",
    "prononcé",
    "répété",
    "conclu",
    "achevé",
    "terminé",
    "glissé",
    "lâché",
    "hasardé",
    "suggéré",
    "répliqué",
    "rétorqué",
    "riposté",
    "tonné",
    "persiflé",
    "susurré",
    "chantonné",
    "renchéri",
    "hélé",
    "pesté",
    "clamé",
    "vociféré",
    "bougonné",
    "ronchonné",
    "glapi",
    "esclaffé",
    "gémi",
    "sangloté",
    "couiné",
    "grondé",
    "rugi",
    "haleté",
    "croassé",
    "hoqueté",
];

const FR_THOUGHT_VERBS: &[&str] = &[
    "pensa",
    "pensai",
    "pensais",
    "pensait",
    "pensèrent",
    "pense",
    "songea",
    "songeai",
    "songeait",
    "songe",
    "se dit",
    "me dis",
    "se demandait",
    "se demanda",
    "me demandai",
    "me demandais",
    "réfléchit",
    "réfléchis",
    "comprit",
    "compris",
    "estima",
    "jugea",
    "imagina",
];

/// French thought past participles used in compound-tense incises (`a-t-il pensé`,
/// `ai-je songé`; note `demandé` is handled only when reflexive `s'est demandé` / `me suis demandé`).
const FR_THOUGHT_PAST_PARTICIPLES: &[&str] = &[
    "pensé",
    "songé",
    "réfléchi",
    "compris",
    "estimé",
    "jugé",
    "imaginé",
];

/// Object clitics that can immediately precede a French inverted speech verb (`lui répondis-je`,
/// `leur dis-je`, `me dit-il`, `nous demanda-t-elle`).
const FR_PREVERB_CLITICS: &[&str] = &["lui", "leur", "me", "te", "nous", "vous", "le", "la", "les"];

const EN_SPEECH_VERBS: &[&str] = &[
    "said",
    "cried",
    "called",
    "asked",
    "replied",
    "answered",
    "whispered",
    "murmured",
    "muttered",
    "shouted",
    "yelled",
    "screamed",
    "exclaimed",
    "added",
    "continued",
    "resumed",
    "interrupted",
    "explained",
    "declared",
    "stated",
    "observed",
    "remarked",
    "insisted",
    "protested",
    "demanded",
    "inquired",
    "began",
    "finished",
    "concluded",
    "snapped",
    "growled",
    "sighed",
    "laughed",
    "stammered",
    "stuttered",
    "repeated",
    "warned",
    "urged",
    "implored",
    "begged",
    "pleaded",
    "retorted",
    "groaned",
    "sobbed",
    "gasped",
    "barked",
    "hissed",
    "spat",
    "bellowed",
    "roared",
    "hollered",
    "yelling",
    "shouting",
    "screaming",
    "whispering",
    "murmuring",
    "muttering",
    "calling",
    "crying",
    "barking",
    "growling",
    "snapping",
    "asking",
    "answering",
    "replying",
    "went",
];

const EN_THOUGHT_VERBS: &[&str] = &[
    "thought",
    "wondered",
    "mused",
    "reflected",
    "realized",
    "thinking",
    "wondering",
    "musing",
];

/// Structured hint extracted from an incise (`s'écria Ogilvy`, `fit-il`, `demandai-je`, `said Henderson`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InciseInfo {
    pub verb: String,
    pub is_thought: bool,
    pub explicit_name: Option<String>,
    pub pronoun_gender: GenderHint,
    /// True when the incise explicitly attributes speech to the 1st-person narrator (`dis-je`,
    /// `demandai-je`, `I said`, `said I`).
    pub is_first_person: bool,
}

/// One atomic sub-segment produced by splitting a `ProjectedUnit`'s French text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAtom {
    pub fr_text: String,
    pub segment_kind: SegmentKind,
    pub incise: Option<InciseInfo>,
    /// Leading vocative name inside a dialogue line (e.g. `"Henderson"` in `--Henderson! cria-t-il`),
    /// which identifies the `addressee` rather than the `speaker`.
    pub vocative_addressee: Option<String>,
    /// True when this `Narration` atom came from an inline literary parenthetical stage direction
    /// inside a dialogue paragraph (e.g. `(Aldric secoua tristement la tête.)`).
    pub is_parenthetical_action: bool,
}

/// Strip inline semantic italic markers (`<i>`, `</i>`, `<em>`, `</em>`) cleanly while collapsing
/// any residual double spaces so HTML tags never leak into TTS text or `CastBible` quotes.
pub fn strip_italic_tags(s: &str) -> String {
    if !s.contains('<') {
        return s.to_string();
    }
    let cleaned = s
        .replace("<i>", "")
        .replace("</i>", "")
        .replace("<em>", "")
        .replace("</em>", "")
        .replace("<I>", "")
        .replace("</I>", "")
        .replace("<EM>", "")
        .replace("</EM>", "");
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Parse one aligned EN+FR unit into 1..N atomic segments (`Dialogue` / `Attribution` /
/// `InternalMonologue` / `Narration`), taking into account whether the parent paragraph is
/// already an active dialogue turn.
pub fn parse_unit_atoms(
    fr_text: &str,
    en_text: &str,
    in_dialogue_paragraph: bool,
) -> Vec<ParsedAtom> {
    let mut atoms = parse_unit_atoms_raw(fr_text, en_text, in_dialogue_paragraph);
    for atom in &mut atoms {
        if atom.fr_text.contains('<') {
            atom.fr_text = strip_italic_tags(&atom.fr_text);
        }
    }
    atoms.retain(|a| !a.fr_text.trim().is_empty());
    atoms
}

fn unwrap_outer_parens(s: &str) -> Option<&str> {
    let t = s.trim();
    if t.starts_with('(') && t.ends_with(')') && t.len() >= 2 {
        let inner = t[1..t.len() - 1].trim();
        // Verify the opening '(' actually matches the final ')' (no intermediate close-then-reopen)
        let mut depth = 0i32;
        for (i, ch) in t.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 && i + 1 < t.len() {
                        return None;
                    }
                }
                _ => {}
            }
        }
        if depth == 0 && !inner.is_empty() {
            return Some(inner);
        }
    }
    None
}

fn is_literary_parenthetical_stage_direction(inner: &str) -> bool {
    let t = inner.trim();
    if t.split_whitespace().count() < 3 {
        return false;
    }
    if starts_with_dialogue_dash(t) {
        return false;
    }
    let first_alpha = t
        .trim_start_matches(['«', '“', '"', ' '])
        .chars()
        .next()
        .is_some_and(char::is_uppercase);
    first_alpha
}

fn push_normal_piece(pieces: &mut Vec<(String, Option<SegmentKind>)>, slice: &str) {
    if slice.is_empty() {
        return;
    }
    if let Some((last_txt, None)) = pieces.last_mut() {
        last_txt.push_str(slice);
    } else {
        pieces.push((slice.to_string(), None));
    }
}

fn find_matching_close_paren(s: &str, open_abs: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (rel, ch) in s[open_abs..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_abs + rel + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Split a unit containing an embedded `<i>...</i>` / `<em>...</em>` thought clause (`>= 3` words,
/// or `>= 2` inside parentheses) OR an embedded literary parenthetical stage direction
/// `(Uppercase... >= 3 words)` into ordered pieces `(slice, kind_hint)`.
fn split_embedded_italics_and_parens(s: &str) -> Option<Vec<(String, Option<SegmentKind>)>> {
    if !s.as_bytes().contains(&b'<') && !s.as_bytes().contains(&b'(') {
        return None;
    }
    let mut pieces: Vec<(String, Option<SegmentKind>)> = Vec::new();
    let mut cursor = 0usize;
    let mut found_special = false;
    let lower_ascii = s.to_ascii_lowercase();

    while cursor < s.len() {
        let rest_low = &lower_ascii[cursor..];
        let next_i = rest_low.find("<i>");
        let next_em = rest_low.find("<em>");
        let next_it = match (next_i, next_em) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let next_paren = rest_low.find('(');

        let next_pos = match (next_it, next_paren) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let Some(rel) = next_pos else {
            push_normal_piece(&mut pieces, &s[cursor..]);
            break;
        };

        let abs = cursor + rel;
        if rest_low[rel..].starts_with("<i>") || rest_low[rel..].starts_with("<em>") {
            let (open_len, close_tag) = if rest_low[rel..].starts_with("<i>") {
                (3usize, "</i>")
            } else {
                (4usize, "</em>")
            };
            let after_open = abs + open_len;
            if let Some(close_rel) = lower_ascii[after_open..].find(close_tag) {
                let inner_raw = s[after_open..after_open + close_rel].trim();
                let mut close_end = after_open + close_rel + close_tag.len();
                let (inner_unwrapped, was_paren) = match unwrap_outer_parens(inner_raw) {
                    Some(u) => (u, true),
                    None => (inner_raw, false),
                };
                let wc = inner_unwrapped.split_whitespace().count();
                let is_monologue = (was_paren && wc >= 2) || wc >= 3;
                if is_monologue {
                    // Absorb consecutive trailing sentence punctuation immediately after `</i>`
                    // (e.g. `<i>Thought</i>.`, `<i>Thought</i>...`, `<i>Thought ?</i>.`) without
                    // spawning orphaned punctuation-only atoms (rust-perf-reviewer #2).
                    let mut mono_txt = inner_unwrapped.to_string();
                    let already_term = mono_txt.ends_with(['.', '!', '?', '…']);
                    while close_end < s.len() {
                        let Some(ch) = s[close_end..].chars().next() else {
                            break;
                        };
                        if matches!(ch, '.' | '!' | '?' | '…') {
                            if !already_term {
                                mono_txt.push(ch);
                            }
                            close_end += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    push_normal_piece(&mut pieces, &s[cursor..abs]);
                    pieces.push((mono_txt, Some(SegmentKind::InternalMonologue)));
                    cursor = close_end;
                    found_special = true;
                    continue;
                }
            }
            // Short emphasis italic (1-2 words) -> keep inline in normal text without splitting!
            let advance = after_open.min(s.len());
            push_normal_piece(&mut pieces, &s[cursor..advance]);
            cursor = advance;
            continue;
        }

        // Parenthetical candidate starting at `abs` (balanced depth)
        if let Some(close_end) = find_matching_close_paren(s, abs) {
            let cand = &s[abs..close_end];
            if let Some(inner) = unwrap_outer_parens(cand) {
                let inner_low = inner.to_ascii_lowercase();
                if !inner_low.contains("<i>")
                    && !inner_low.contains("<em>")
                    && is_literary_parenthetical_stage_direction(inner)
                {
                    push_normal_piece(&mut pieces, &s[cursor..abs]);
                    pieces.push((inner.to_string(), Some(SegmentKind::Narration)));
                    cursor = close_end;
                    found_special = true;
                    continue;
                }
            }
        }
        // Not a stage direction -> advance past '(' keeping text contiguous
        let advance = abs + 1;
        push_normal_piece(&mut pieces, &s[cursor..advance]);
        cursor = advance;
    }

    if !found_special {
        return None;
    }

    let cleaned: Vec<(String, Option<SegmentKind>)> = pieces
        .into_iter()
        .filter_map(|(txt, kind)| {
            let t = txt.trim();
            if t.is_empty() {
                None
            } else {
                Some((t.to_string(), kind))
            }
        })
        .collect();

    if cleaned.len() > 1
        || cleaned
            .first()
            .is_some_and(|(_, k)| *k == Some(SegmentKind::InternalMonologue))
    {
        Some(cleaned)
    } else {
        None
    }
}

fn parse_unit_atoms_raw(
    fr_text: &str,
    en_text: &str,
    in_dialogue_paragraph: bool,
) -> Vec<ParsedAtom> {
    let fr_trim = fr_text.trim();
    if fr_trim.is_empty() {
        return Vec::new();
    }

    // 1. Check EPUB/Markdown-style full-clause italics (`<i>...</i>`, `<em>...</em>`, `*...*`,
    //    including parenthetical thoughts `<i>(« ... », j'en ai ma claque.)</i>`)
    //    for deterministic `InternalMonologue` detection.
    if let Some(inner_raw) = strip_full_italics(fr_trim) {
        let (inner, was_paren) = match unwrap_outer_parens(&inner_raw) {
            Some(u) => (u.to_string(), true),
            None => (inner_raw, false),
        };
        let wc = inner.split_whitespace().count();
        if (was_paren && wc >= 2) || wc >= 3 {
            return vec![ParsedAtom {
                fr_text: inner,
                segment_kind: SegmentKind::InternalMonologue,
                incise: None,
                vocative_addressee: None,
                is_parenthetical_action: false,
            }];
        }
    }

    // 1b. Standalone non-italic literary parenthetical stage direction inside a dialogue paragraph
    //     (e.g. `(Aldric secoua tristement la tête.)`, `(Les lèvres pâles de Tomas se retroussèrent.)`).
    if in_dialogue_paragraph {
        if let Some(inner) = unwrap_outer_parens(fr_trim) {
            if !inner.contains("<i>") && is_literary_parenthetical_stage_direction(inner) {
                return vec![ParsedAtom {
                    fr_text: inner.to_string(),
                    segment_kind: SegmentKind::Narration,
                    incise: None,
                    vocative_addressee: None,
                    is_parenthetical_action: true,
                }];
            }
        }
    }

    // 1c. Embedded italic thought or parenthetical stage direction inside a multi-clause unit
    //     (e.g. `— Pitié ! <i>(« Pitié », j'en ai ma claque.)</i> Vous devez me croire !` or
    //      `— Elle n'est pas ici. (Aldric secoua la tête.) Ça, on peut dire que…`).
    if let Some(pieces) = split_embedded_italics_and_parens(fr_trim) {
        let mut out = Vec::new();
        let mut active_dlg =
            in_dialogue_paragraph || starts_with_dialogue_dash(fr_trim) || fr_trim.starts_with('«');
        for (piece_txt, special_kind) in pieces {
            match special_kind {
                Some(SegmentKind::InternalMonologue) => {
                    out.push(ParsedAtom {
                        fr_text: piece_txt,
                        segment_kind: SegmentKind::InternalMonologue,
                        incise: None,
                        vocative_addressee: None,
                        is_parenthetical_action: false,
                    });
                }
                Some(SegmentKind::Narration) => {
                    out.push(ParsedAtom {
                        fr_text: piece_txt,
                        segment_kind: SegmentKind::Narration,
                        incise: None,
                        vocative_addressee: None,
                        is_parenthetical_action: true,
                    });
                }
                _ => {
                    let sub = parse_unit_atoms_raw(&piece_txt, en_text, active_dlg);
                    if sub.iter().any(|a| a.segment_kind == SegmentKind::Dialogue) {
                        active_dlg = true;
                    }
                    out.extend(sub);
                }
            }
        }
        return out;
    }

    // 2. Check closing French guillemet at start of unit (`» remarque Valen.` or
    //    `» Le vieux garde a l'air surpris.`): closes the preceding quote cleanly instead of
    //    spilling narration into `Dialogue`!
    if fr_trim.starts_with('»') || fr_trim.starts_with('”') {
        let sep_len = fr_trim.chars().next().map_or(1, char::len_utf8);
        let after_close = fr_trim[sep_len..].trim();
        if after_close.is_empty() {
            return Vec::new();
        }
        if let Some((inc_len, inc_info)) = match_fr_incise_prefix(after_close) {
            let inc_str = after_close[..inc_len].trim();
            let rest = after_close[inc_len..].trim();
            let mut out = vec![ParsedAtom {
                fr_text: inc_str.to_string(),
                segment_kind: SegmentKind::Attribution,
                incise: Some(inc_info),
                vocative_addressee: None,
                is_parenthetical_action: false,
            }];
            if !rest.is_empty() {
                out.push(ParsedAtom {
                    fr_text: rest.to_string(),
                    segment_kind: SegmentKind::Narration,
                    incise: None,
                    vocative_addressee: None,
                    is_parenthetical_action: false,
                });
            }
            return out;
        }
        return vec![ParsedAtom {
            fr_text: after_close.to_string(),
            segment_kind: SegmentKind::Narration,
            incise: None,
            vocative_addressee: None,
            is_parenthetical_action: false,
        }];
    }

    // 2b. Check orphaned leading comma followed directly by an incise (`, a-t-il murmuré...`),
    //     left when an upstream sentence split detached the closing quote.
    if let Some(after_comma) = fr_trim.strip_prefix(',').map(str::trim) {
        if let Some((inc_len, inc_info)) = match_fr_incise_prefix(after_comma) {
            let inc_str = after_comma[..inc_len].trim();
            let rest = after_comma[inc_len..].trim();
            let mut out = vec![ParsedAtom {
                fr_text: inc_str.to_string(),
                segment_kind: SegmentKind::Attribution,
                incise: Some(inc_info),
                vocative_addressee: None,
                is_parenthetical_action: false,
            }];
            if !rest.is_empty() {
                out.push(ParsedAtom {
                    fr_text: rest.to_string(),
                    segment_kind: SegmentKind::Narration,
                    incise: None,
                    vocative_addressee: None,
                    is_parenthetical_action: false,
                });
            }
            return out;
        }
    }

    // 3. Determine whether this unit belongs to direct dialogue.
    let starts_fr_dash = starts_with_dialogue_dash(fr_trim);
    let starts_fr_guillemet = fr_trim.starts_with('«');
    let fr_ends_orphan_close = fr_trim.ends_with('»') && !fr_trim.contains('«');
    let en_trim = en_text.trim();
    let en_ends_orphan_close = en_trim.ends_with('”') && !en_trim.contains('“');
    let en_is_dialogue = is_en_dialogue_unit(en_text);
    let is_dialogue = starts_fr_dash
        || starts_fr_guillemet
        || in_dialogue_paragraph
        || en_is_dialogue
        || fr_ends_orphan_close
        || en_ends_orphan_close;

    if !is_dialogue {
        // 3a. Mid-sentence colon-introduced French guillemets (`le garde a répété : « ... »`).
        if let Some(split) = split_mid_sentence_guillemet(fr_trim, en_text) {
            return split;
        }
        // 3b. Unquoted inline thought incise (`Curieux, a-t-il pensé.` / `Étrange, pensa-t-il.`).
        let en_incise = extract_en_incise(en_text);
        if let Some(thought_atoms) = split_fr_thought_and_incise(fr_trim, en_incise.as_ref()) {
            return thought_atoms;
        }
        // Pure narration (handles inline scare quotes like `pour voir “les hommes morts”`
        // and inline parenthetical `--car j'aimais...--` without false positives!).
        return vec![ParsedAtom {
            fr_text: fr_trim.to_string(),
            segment_kind: SegmentKind::Narration,
            incise: None,
            vocative_addressee: None,
            is_parenthetical_action: false,
        }];
    }

    // 3. Inside a dialogue unit: first check for trailing `.--` narrative resumption
    //    (e.g. `--Comment? fit-il.--Il est sourd d’une oreille.`).
    let (dialogue_part, trailing_narration) = split_trailing_narration(fr_trim);
    let en_incise = extract_en_incise(en_text);
    let en_reopens_quote = en_reopens_quote_after_incise(en_text);

    let mut atoms =
        split_fr_dialogue_and_incise(dialogue_part, en_incise.as_ref(), en_reopens_quote);

    if let Some(narr) = trailing_narration {
        let narr_clean = narr.trim();
        if !narr_clean.is_empty() {
            atoms.push(ParsedAtom {
                fr_text: narr_clean.to_string(),
                segment_kind: SegmentKind::Narration,
                incise: None,
                vocative_addressee: None,
                is_parenthetical_action: false,
            });
        }
    }

    // If a thought verb was detected in the incise (`pensa-t-il` / `thought he`),
    // upgrade the spoken atoms to `InternalMonologue`.
    let is_thought = atoms
        .iter()
        .any(|a| a.incise.as_ref().is_some_and(|i| i.is_thought));
    if is_thought {
        for atom in &mut atoms {
            if atom.segment_kind == SegmentKind::Dialogue {
                atom.segment_kind = SegmentKind::InternalMonologue;
            }
        }
    }

    atoms
}

/// Split mid-sentence French guillemets introduced by `: «`, `. «`, or `, «`,
/// tolerating Unicode NBSP (`\u{00a0}`) and narrow NBSP (`\u{202f}`).
fn split_mid_sentence_guillemet(fr_trim: &str, en_text: &str) -> Option<Vec<ParsedAtom>> {
    let mut found: Option<(usize, usize)> = None;
    let mut iter = fr_trim.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if matches!(ch, ':' | '.' | ',') {
            let mut look = iter.clone();
            while let Some((_, ws)) = look.peek().copied() {
                if ws.is_whitespace() {
                    look.next();
                } else {
                    break;
                }
            }
            if let Some((g_idx, '«')) = look.peek().copied() {
                found = Some((idx + ch.len_utf8(), g_idx));
                break;
            }
        }
    }
    let (lead_end, guil_pos) = found?;
    let lead = fr_trim[..lead_end].trim();
    let after_open = fr_trim[guil_pos + '«'.len_utf8()..].trim();
    if lead.is_empty() || after_open.is_empty() {
        return None;
    }

    let mut atoms = vec![ParsedAtom {
        fr_text: lead.to_string(),
        segment_kind: SegmentKind::Narration,
        incise: None,
        vocative_addressee: None,
        is_parenthetical_action: false,
    }];
    let en_incise = extract_en_incise(en_text);

    if let Some(close_rel) = after_open.find('»') {
        let quoted = after_open[..close_rel].trim();
        let tail = after_open[close_rel + '»'.len_utf8()..].trim();
        if !quoted.is_empty() {
            atoms.push(ParsedAtom {
                fr_text: quoted.to_string(),
                segment_kind: SegmentKind::Dialogue,
                incise: en_incise.clone(),
                vocative_addressee: detect_vocative_addressee(quoted),
                is_parenthetical_action: false,
            });
        }
        if !tail.is_empty() {
            if let Some((inc_len, inc_info)) = match_fr_incise_prefix(tail) {
                let inc_str = tail[..inc_len].trim();
                let rest = tail[inc_len..].trim();
                atoms.push(ParsedAtom {
                    fr_text: inc_str.to_string(),
                    segment_kind: SegmentKind::Attribution,
                    incise: Some(inc_info),
                    vocative_addressee: None,
                    is_parenthetical_action: false,
                });
                if !rest.is_empty() {
                    atoms.push(ParsedAtom {
                        fr_text: rest.to_string(),
                        segment_kind: SegmentKind::Narration,
                        incise: None,
                        vocative_addressee: None,
                        is_parenthetical_action: false,
                    });
                }
            } else {
                atoms.push(ParsedAtom {
                    fr_text: tail.to_string(),
                    segment_kind: SegmentKind::Narration,
                    incise: None,
                    vocative_addressee: None,
                    is_parenthetical_action: false,
                });
            }
        }
    } else {
        // Opening quote stays open into the next unit/sentence
        atoms.push(ParsedAtom {
            fr_text: after_open.to_string(),
            segment_kind: SegmentKind::Dialogue,
            incise: en_incise,
            vocative_addressee: detect_vocative_addressee(after_open),
            is_parenthetical_action: false,
        });
    }
    Some(atoms)
}

/// Split an unquoted French thought sentence followed by an explicit thought incise:
/// - `Curieux, a-t-il pensé.` -> `[InternalMonologue("Curieux,"), Attribution("a-t-il pensé.")]`
/// - `Étrange, pensa-t-il.` -> `[InternalMonologue("Étrange,"), Attribution("pensa-t-il.")]`
fn split_fr_thought_and_incise(
    fr_trim: &str,
    en_incise: Option<&InciseInfo>,
) -> Option<Vec<ParsedAtom>> {
    for (idx, ch) in fr_trim.char_indices() {
        if !matches!(ch, ',' | '!' | '?') {
            continue;
        }
        let after_punct = idx + ch.len_utf8();
        let rest = fr_trim[after_punct..].trim_start();
        if rest.is_empty() {
            continue;
        }
        let Some((inc_len, mut inc_info)) = match_fr_incise_prefix(rest) else {
            continue;
        };
        if !inc_info.is_thought {
            continue;
        }
        if !inc_info.is_first_person && inc_info.explicit_name.is_none() {
            if let Some(en) = en_incise {
                if en.is_first_person {
                    inc_info.is_first_person = true;
                } else if en.explicit_name.is_some() {
                    inc_info.explicit_name = en.explicit_name.clone();
                }
                if inc_info.pronoun_gender == GenderHint::Unknown {
                    inc_info.pronoun_gender = en.pronoun_gender;
                }
            }
        }
        let before = fr_trim[..after_punct].trim();
        let inc_str = rest[..inc_len].trim();
        let after = rest[inc_len..].trim();
        if before.is_empty() || inc_str.is_empty() {
            continue;
        }
        let mut atoms = vec![
            ParsedAtom {
                fr_text: before.to_string(),
                segment_kind: SegmentKind::InternalMonologue,
                incise: Some(inc_info.clone()),
                vocative_addressee: None,
                is_parenthetical_action: false,
            },
            ParsedAtom {
                fr_text: inc_str.to_string(),
                segment_kind: SegmentKind::Attribution,
                incise: Some(inc_info),
                vocative_addressee: None,
                is_parenthetical_action: false,
            },
        ];
        if !after.is_empty() {
            atoms.push(ParsedAtom {
                fr_text: after.to_string(),
                segment_kind: SegmentKind::Narration,
                incise: None,
                vocative_addressee: None,
                is_parenthetical_action: false,
            });
        }
        return Some(atoms);
    }
    None
}

/// Detect whether the English text opens or consists primarily of quoted direct speech
/// (ignoring short inline scare-quotes embedded deep inside narration, and never matching
/// plain unquoted narrative sentences containing verbs like `"he called over the palings"`).
fn is_en_dialogue_unit(en_text: &str) -> bool {
    let t = en_text.trim();
    if t.starts_with('“') || t.starts_with('"') {
        return true;
    }
    // Only treat unquoted EN as dialogue if it is an ALL-CAPS CP-split word sequence
    // containing an explicit speech incise (e.g. `GOOD HEAVENS SAID OGILVY`).
    let has_lowercase = t.chars().any(char::is_lowercase);
    if !has_lowercase && extract_en_incise(t).is_some() {
        return true;
    }
    false
}

fn starts_with_dialogue_dash(s: &str) -> bool {
    s.starts_with("--") || s.starts_with('—') || s.starts_with('–') || s.starts_with("- ")
}

fn strip_leading_dialogue_marker(s: &str) -> &str {
    let s = s.trim_start();
    if let Some(rest) = s.strip_prefix("--") {
        rest.trim_start()
    } else if let Some(rest) = s.strip_prefix('—') {
        rest.trim_start()
    } else if let Some(rest) = s.strip_prefix('–') {
        rest.trim_start()
    } else if let Some(rest) = s.strip_prefix('«') {
        rest.trim_start()
    } else {
        s
    }
}

fn strip_full_italics(s: &str) -> Option<String> {
    for (open, close) in [("<i>", "</i>"), ("<em>", "</em>"), ("*", "*")] {
        if s.starts_with(open) && s.ends_with(close) && s.len() > open.len() + close.len() {
            let inner = s[open.len()..s.len() - close.len()].trim();
            if !inner.is_empty() && !inner.contains(open) {
                return Some(inner.to_string());
            }
        }
    }
    None
}

/// Split French `--Comment? fit-il.--Il est sourd d'une oreille.` into
/// `("--Comment? fit-il.", Some("Il est sourd d'une oreille."))`.
fn split_trailing_narration(s: &str) -> (&str, Option<&str>) {
    for pat in [".--", ".—", ".–", "!--", "?--"] {
        if let Some(pos) = s.find(pat) {
            // Ensure this isn't at the very beginning and follows a speech verb incise.
            if pos >= 6 {
                let left = &s[..pos + 1]; // include `.` / `!` / `?`
                let right = &s[pos + pat.len()..];
                if extract_fr_incise(left).is_some() && !right.trim().is_empty() {
                    return (left, Some(right));
                }
            }
        }
    }
    (s, None)
}

/// Split a French dialogue unit around an inline/trailing incise:
/// - `--Ciel! s’écria Ogilvy,` -> `[Dialogue("Ciel!"), Attribution("s’écria Ogilvy,")]`
/// - `--Henderson! cria-t-il, avez-vous vu le météore?` ->
///   `[Dialogue("Henderson!"), Attribution("cria-t-il,"), Dialogue("avez-vous vu le météore?")]`
/// - `--Halte! cria-t-il, quand je fus à dix mètres de lui. Je m’arrêtai.` (EN has no 2nd quote) ->
///   `[Dialogue("Halte!"), Attribution("cria-t-il,"), Narration("quand je fus à dix mètres de lui. Je m’arrêtai.")]`
/// - `--Eh bien? demanda Henderson.` -> `[Dialogue("Eh bien?"), Attribution("demanda Henderson.")]`
fn split_fr_dialogue_and_incise(
    raw: &str,
    en_incise: Option<&InciseInfo>,
    en_reopens_quote: Option<bool>,
) -> Vec<ParsedAtom> {
    let body = strip_leading_dialogue_marker(raw)
        .trim_end_matches('»')
        .trim();

    // Candidate split points right after `!`, `?`, `,`, `…`, or `»` where a French speech verb starts.
    for (idx, ch) in body.char_indices() {
        if !matches!(ch, '!' | '?' | ',' | '…' | '»') {
            continue;
        }
        let after_punct = idx + ch.len_utf8();
        let rest = body[after_punct..].trim_start_matches(|c: char| c.is_whitespace() || c == '»');
        if rest.is_empty() {
            continue;
        }
        let Some((mut incise_len, mut incise_info)) = match_fr_incise_prefix(rest) else {
            continue;
        };

        // Enrich with English incise if FR only had a pronoun or vice-versa.
        if !incise_info.is_first_person && incise_info.explicit_name.is_none() {
            if let Some(en) = en_incise {
                if en.is_first_person {
                    incise_info.is_first_person = true;
                } else if en.explicit_name.is_some() {
                    incise_info.explicit_name = en.explicit_name.clone();
                }
                if incise_info.pronoun_gender == GenderHint::Unknown {
                    incise_info.pronoun_gender = en.pronoun_gender;
                }
            }
        }

        let before = body[..after_punct].trim().trim_end_matches('»').trim();
        let mut incise_str = rest[..incise_len].trim();
        let mut after = rest[incise_len..].trim();

        // If the incise stopped at `,` and is immediately followed by a descriptive narrator modifier
        // (`hurla-t-il, sur un ton qui dut parvenir jusqu'au cylindre. Maintenant...`,
        //  `couina Soren, les larmes aux yeux. J'ai entendu...`,
        //  `coupa Inès, soudain très calme.`), fold the descriptive clause into `Attribution`!
        let mut folded_comma_modifier = false;
        if en_reopens_quote != Some(false)
            && incise_str.ends_with(',')
            && starts_with_narrative_modifier(after)
        {
            let ws_gap = rest[incise_len..].len() - after.len();
            if let Some(dot_pos) = after.find(". ") {
                let extra_end = incise_len + ws_gap + dot_pos + 1;
                if extra_end <= rest.len() {
                    incise_len = extra_end;
                    incise_str = rest[..incise_len].trim();
                    after = rest[incise_len..].trim();
                    folded_comma_modifier = true;
                }
            } else if after.ends_with('.') && after.split_whitespace().count() <= 14 {
                incise_len = rest.len();
                incise_str = rest[..incise_len].trim();
                after = "";
                folded_comma_modifier = true;
            }
        }

        let vocative = detect_vocative_addressee(before);

        let mut atoms = Vec::new();
        if !before.is_empty() {
            atoms.push(ParsedAtom {
                fr_text: before.to_string(),
                segment_kind: SegmentKind::Dialogue,
                incise: Some(incise_info.clone()),
                vocative_addressee: vocative.clone(),
                is_parenthetical_action: false,
            });
        }
        if !incise_str.is_empty() {
            atoms.push(ParsedAtom {
                fr_text: incise_str.to_string(),
                segment_kind: SegmentKind::Attribution,
                incise: Some(incise_info.clone()),
                vocative_addressee: None,
                is_parenthetical_action: false,
            });
        }
        if !after.is_empty() {
            let after_is_narration = if folded_comma_modifier && en_reopens_quote.is_none() {
                starts_with_explicit_narration(&after.to_ascii_lowercase())
            } else {
                classify_post_incise_tail(incise_str, after, en_reopens_quote)
            };
            atoms.push(ParsedAtom {
                fr_text: after.to_string(),
                segment_kind: if after_is_narration {
                    SegmentKind::Narration
                } else {
                    SegmentKind::Dialogue
                },
                incise: if after_is_narration {
                    None
                } else {
                    Some(incise_info)
                },
                vocative_addressee: None,
                is_parenthetical_action: false,
            });
        }
        return atoms;
    }

    // No inline FR incise found — keep single Dialogue atom, carrying EN incise if present.
    vec![ParsedAtom {
        fr_text: body.to_string(),
        segment_kind: SegmentKind::Dialogue,
        incise: en_incise.cloned(),
        vocative_addressee: detect_vocative_addressee(body),
        is_parenthetical_action: false,
    }]
}

/// Decide whether the French text immediately following an incise (`after`) is a narrative
/// resumption (`Narration`) or a resumed quotation (`Dialogue`), using aligned English
/// quotation marks as a deterministic zero-LLM oracle whenever available.
fn classify_post_incise_tail(
    incise_str: &str,
    after: &str,
    en_reopens_quote: Option<bool>,
) -> bool {
    let after_lower = after.to_ascii_lowercase();
    let starts_explicit_narr = starts_with_explicit_narration(&after_lower);
    if starts_explicit_narr {
        return true;
    }

    match en_reopens_quote {
        Some(false) => {
            // Aligned EN clearly does NOT open a second quotation after the incise -> Narration!
            true
        }
        Some(true) => {
            // Aligned EN DOES reopen a second quotation after the incise -> Dialogue!
            false
        }
        None => {
            // No EN quote structure available: a period-terminated incise usually resumes narration
            // unless the tail starts with a dialogue marker.
            incise_str.ends_with('.')
                && !starts_with_dialogue_dash(after)
                && !after.starts_with('«')
        }
    }
}

/// Inspect the aligned English sentence to determine whether a second quotation opens AFTER
/// the speech incise (returns `None` when EN has no standard quotation marks to judge from).
fn en_reopens_quote_after_incise(en_text: &str) -> Option<bool> {
    let mut quote_spans: Vec<(usize, usize)> = Vec::new();
    let mut open_pos: Option<usize> = None;
    for (idx, ch) in en_text.char_indices() {
        match ch {
            '“' => {
                if open_pos.is_none() {
                    open_pos = Some(idx);
                }
            }
            '”' => {
                if let Some(start) = open_pos.take() {
                    quote_spans.push((start, idx + ch.len_utf8()));
                }
            }
            '"' => {
                if let Some(start) = open_pos.take() {
                    quote_spans.push((start, idx + 1));
                } else {
                    open_pos = Some(idx);
                }
            }
            _ => {}
        }
    }
    // Unclosed trailing quote (multi-sentence paragraph continuation in EN, e.g. `“...”, I said; “...`)
    if let Some(start) = open_pos {
        quote_spans.push((start, en_text.len()));
    }

    if quote_spans.is_empty() {
        return None;
    }
    if quote_spans.len() == 1 {
        // Only one quoted span in the entire EN unit -> anything after the incise is narration!
        return Some(false);
    }

    // Multiple quoted spans: check whether the LAST span actually reaches near the end of EN
    // (if substantial unquoted narrative follows the last quote, e.g. `“Thenks;” and all three of them laughed.`,
    // the trailing French clause is narration).
    let last_end = quote_spans.last().unwrap().1;
    let trailing_en = en_text[last_end..].trim();
    if trailing_en.split_whitespace().count() >= 4 {
        return Some(false);
    }
    Some(true)
}

fn starts_with_explicit_narration(after_lower: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "et il ",
        "et ils ",
        "et elle ",
        "et elles ",
        "et je ",
        "et nous ",
        "et tous ",
        "puis il ",
        "puis elle ",
        "puis je ",
        "quand je ",
        "quand il ",
        "quand elle ",
        "alors il ",
        "alors elle ",
        "alors je ",
    ];
    PREFIXES.iter().any(|p| after_lower.starts_with(p))
}

fn starts_with_narrative_modifier(after: &str) -> bool {
    let lower = after.to_lowercase();
    const MODS: &[&str] = &[
        "en ",
        "dont ",
        "qui ",
        "que ",
        "qu'",
        "qu’",
        "où ",
        "sur un ",
        "sur le ",
        "d'une ",
        "d’une ",
        "d'un ",
        "d’un ",
        "avec ",
        "sans ",
        "pour ",
        "toussant",
        "fronçant",
        "pendant ",
        "les larmes ",
        "les yeux ",
        "les dents ",
        "les poings ",
        "les veines ",
        "les sourcils ",
        "les épaules ",
        "le regard ",
        "le visage ",
        "la voix ",
        "la gorge ",
        "soudain ",
        "tout à coup ",
        "à voix ",
        "tout bas",
        "presque ",
        "doucement",
        "calmement",
        "froidement",
        "brusquement",
        "sèchement",
    ];
    MODS.iter().any(|m| lower.starts_with(m))
}

/// Match a French incise at the start of `s`, e.g.:
/// - `s’écria Ogilvy,`
/// - `cria-t-il,`
/// - `demandai-je.` / `demandai-je?`
/// - `lui répondis-je,` / `leur dis-je en me remettant en route.`
/// - `dit la femme en se penchant par-dessus la barrière.`
///
/// Returns `(byte_len_of_incise_clause, InciseInfo)`.
fn match_fr_incise_prefix(s: &str) -> Option<(usize, InciseInfo)> {
    // End of the incise clause is the first `,`, `.`, `;`, `:`, `?`, `!`, or end-of-string.
    let end_byte = s
        .char_indices()
        .find(|(_, c)| matches!(c, ',' | '.' | ';' | ':' | '?' | '!'))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(s.len());

    let clause = s[..end_byte].trim();
    // An incise clause with participial/prepositional stage directions (`dit la femme en se penchant
    // par-dessus la barrière.`) can legitimately reach ~20 words.
    let words: Vec<&str> = clause.split_whitespace().collect();
    if words.is_empty() || words.len() > 22 {
        return None;
    }

    // Optional leading object clitic (`lui répondis-je`, `leur dis-je`, `me dit-il`)
    let mut verb_word_idx = 0usize;
    let first_raw =
        words[0].trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’');
    let first_lower = first_raw.to_ascii_lowercase();

    let mut is_reflexive_thought = false;
    let (verb_token_lower, is_thought_pre) =
        if matches!(first_lower.as_str(), "se" | "me") && words.len() >= 2 {
            let second = words[1]
                .trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’')
                .to_ascii_lowercase();
            let base_second = second.split('-').next().unwrap_or("");
            let two = format!("{first_lower} {base_second}");
            if FR_THOUGHT_VERBS.contains(&two.as_str()) {
                verb_word_idx = 1;
                is_reflexive_thought = true;
                (second, true)
            } else if FR_PREVERB_CLITICS.contains(&first_lower.as_str()) {
                verb_word_idx = 1;
                (second, false)
            } else {
                return None;
            }
        } else if FR_PREVERB_CLITICS.contains(&first_lower.as_str()) && words.len() >= 2 {
            verb_word_idx = 1;
            let second = words[1]
                .trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’')
                .to_ascii_lowercase();
            (second, false)
        } else {
            (first_lower.clone(), false)
        };

    // Check hyphenated clitic inversion: `cria-t-il`, `fit-il`, `dit-elle`, `demandai-je`, `dis-je`
    let (verb_part, clitic_part) = if let Some((v, rest)) = verb_token_lower.split_once("-t-") {
        (v.to_string(), Some(rest.to_string()))
    } else if let Some((v, rest)) = verb_token_lower.split_once('-') {
        if matches!(rest, "il" | "elle" | "ils" | "elles" | "je" | "on" | "nous") {
            (v.to_string(), Some(rest.to_string()))
        } else {
            (verb_token_lower.clone(), None)
        }
    } else {
        (verb_token_lower.clone(), None)
    };

    let mut name_start_idx = verb_word_idx + 1;
    let (matched_verb, is_thought, mut is_first_person, mut pronoun_gender) =
        if is_reflexive_thought {
            (
                format!("{first_lower} {verb_part}"),
                is_thought_pre,
                false,
                GenderHint::Unknown,
            )
        } else if FR_SPEECH_VERBS.contains(&verb_part.as_str()) {
            (verb_part, false, false, GenderHint::Unknown)
        } else if FR_THOUGHT_VERBS.contains(&verb_part.as_str()) {
            (verb_part, true, false, GenderHint::Unknown)
        } else if let Some((comp_verb, comp_thought, comp_fp, comp_gender, next_idx)) =
            match_fr_compound_incise(&words, verb_word_idx, &first_lower, is_reflexive_thought)
        {
            name_start_idx = next_idx;
            (comp_verb, comp_thought, comp_fp, comp_gender)
        } else {
            return None;
        };

    if let Some(ref clitic) = clitic_part {
        match clitic.as_str() {
            "il" | "ils" => pronoun_gender = GenderHint::Male,
            "elle" | "elles" => pronoun_gender = GenderHint::Female,
            "je" => is_first_person = true,
            _ => {}
        }
    }
    if matched_verb.starts_with("m'") || matched_verb.starts_with("m’") {
        is_first_person = true;
    }

    let mut explicit_name: Option<String> = None;
    let had_clitic = clitic_part.is_some() || pronoun_gender != GenderHint::Unknown;
    if !is_first_person && !had_clitic && words.len() > name_start_idx {
        let tail = words[name_start_idx..].join(" ");
        // Extract first capitalized name token(s) in the subject position
        let name_tokens: Vec<&str> = tail
            .split_whitespace()
            .take_while(|tok| {
                let c = tok.trim_matches(|ch: char| !ch.is_alphabetic() && ch != '\'' && ch != '’');
                c.chars().next().is_some_and(char::is_uppercase)
                    || matches!(c.to_ascii_lowercase().as_str(), "m" | "mme" | "mlle" | "mr")
            })
            .map(|tok| {
                tok.trim_matches(|ch: char| {
                    !ch.is_alphabetic() && ch != '-' && ch != '\'' && ch != '’'
                })
            })
            .filter(|tok| !tok.is_empty())
            .collect();
        if !name_tokens.is_empty() {
            explicit_name = Some(name_tokens.join(" "));
        } else if let Some((nom_role, nom_gender)) =
            extract_fr_nominal_subject(&words[name_start_idx..])
        {
            // Generic book-agnostic nominal speaker in incise (`grommelle le thane`,
            // `risque le petit contremaître`, `dit la femme`, `marmonne le vieux capitaine`).
            explicit_name = Some(nom_role);
            if pronoun_gender == GenderHint::Unknown && nom_gender != GenderHint::Unknown {
                pronoun_gender = nom_gender;
            }
        }
    }

    Some((
        end_byte,
        InciseInfo {
            verb: matched_verb,
            is_thought,
            explicit_name,
            pronoun_gender,
            is_first_person,
        },
    ))
}

/// Match compound-tense French speech/thought incises (`a braillé Marcus.`, `a-t-il pensé.`,
/// `lui ai-je répondu.`, `avait murmuré la femme.`, `s'est-il demandé.`, `se sont-ils écriés.`).
/// Returns `(verb_label, is_thought, is_first_person, gender_hint, next_word_idx)`.
fn match_fr_compound_incise(
    words: &[&str],
    aux_idx: usize,
    first_lower: &str,
    already_reflexive: bool,
) -> Option<(String, bool, bool, GenderHint, usize)> {
    let pp_idx = aux_idx + 1;
    if pp_idx >= words.len() {
        return None;
    }
    let aux_raw = words[aux_idx]
        .trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’')
        .to_ascii_lowercase();
    // Handle leading elided reflexive `s'est` / `s’est` / `s'est-il`
    let (is_refl_elided, aux_core) = if let Some(rest) = aux_raw
        .strip_prefix("s'")
        .or_else(|| aux_raw.strip_prefix("s’"))
    {
        (true, rest)
    } else if let Some(rest) = aux_raw
        .strip_prefix("m'")
        .or_else(|| aux_raw.strip_prefix("m’"))
    {
        (true, rest)
    } else {
        (already_reflexive, aux_raw.as_str())
    };
    let (aux_base, clitic) = if let Some((a, rest)) = aux_core.split_once("-t-") {
        (a, Some(rest))
    } else if let Some((a, rest)) = aux_core.split_once('-') {
        if matches!(rest, "il" | "elle" | "ils" | "elles" | "je" | "on" | "nous") {
            (a, Some(rest))
        } else {
            return None;
        }
    } else {
        (aux_core, None)
    };
    let is_avoir = matches!(
        aux_base,
        "a" | "ai" | "as" | "avons" | "avez" | "ont" | "avait" | "avaient" | "avais" | "eut"
    );
    let is_etre = matches!(aux_base, "est" | "suis" | "sont" | "était" | "étaient");

    let pp_raw = words[pp_idx]
        .trim_matches(|c: char| !c.is_alphabetic() && c != '-')
        .to_lowercase();
    // Accept feminine/plural agreement endings (`-e`, `-s`, `-es`) on past participles
    let pp_candidates = [
        pp_raw.as_str(),
        pp_raw.strip_suffix("es").unwrap_or(""),
        pp_raw.strip_suffix('e').unwrap_or(""),
        pp_raw.strip_suffix('s').unwrap_or(""),
    ];
    let is_nonrefl_etre_speech = is_etre
        && pp_candidates
            .iter()
            .any(|c| !c.is_empty() && FR_ETRE_SPEECH_PARTICIPLES.contains(c));
    if !(is_avoir || is_etre && is_refl_elided || is_nonrefl_etre_speech) {
        return None;
    }
    let matched_speech = pp_candidates
        .iter()
        .find(|c| {
            !c.is_empty()
                && (FR_SPEECH_PAST_PARTICIPLES.contains(c)
                    || (is_etre && FR_ETRE_SPEECH_PARTICIPLES.contains(c)))
        })
        .copied();
    let matched_thought = pp_candidates
        .iter()
        .find(|c| !c.is_empty() && FR_THOUGHT_PAST_PARTICIPLES.contains(c))
        .copied();

    let (pp, is_thought) = if let Some(t) = matched_thought {
        (t, true)
    } else if is_refl_elided && matches!(pp_raw.as_str(), "dit" | "demandé") {
        (if pp_raw == "dit" { "dit" } else { "demandé" }, true)
    } else if let Some(s) = matched_speech {
        (s, false)
    } else {
        return None;
    };

    let mut is_fp = aux_raw.starts_with("m'") || aux_raw.starts_with("m’") || first_lower == "me";
    let mut gender = GenderHint::Unknown;
    if let Some(cl) = clitic {
        match cl {
            "il" | "ils" => gender = GenderHint::Male,
            "elle" | "elles" => gender = GenderHint::Female,
            "je" => is_fp = true,
            _ => {}
        }
    }
    let label = if is_refl_elided {
        format!("s’est {pp}")
    } else {
        format!("{aux_base} {pp}")
    };
    Some((label, is_thought, is_fp, gender, pp_idx + 1))
}

/// Non-speaker common nouns (manner, body parts, environment) excluded from generic nominal
/// speaker discovery in speech incises (`d'une voix rauque`, `le silence`, `le moment`).
const NON_SPEAKER_NOMINAL_HEADS: &[&str] = &[
    "voix", "ton", "air", "silence", "moment", "temps", "coup", "suite", "mot", "mots", "phrase",
    "bras", "tête", "main", "mains", "œil", "yeux", "regard", "visage", "cœur", "corps", "geste",
    "sourire", "rire", "soupir", "pas", "porte", "sol", "mur", "ciel", "nuit", "jour", "vent",
    "feu", "sang", "eau", "terre", "pierre", "table", "salle", "pièce", "chemin", "route", "fond",
    "bout", "côté", "début", "fin", "reste", "monde", "chose", "truc", "rien", "tout", "peur",
    "colère", "fureur", "marche", "course", "souffle", "haleine", "voix", "place", "garde",
    "suite", "voice", "tone", "moment", "time", "silence", "word", "words", "hand", "head", "eye",
    "eyes", "look", "face", "door", "room", "way", "side", "end", "rest", "thing",
];

/// Extract a generic French nominal speaker phrase right after a speech verb
/// (`le thane`, `le petit contremaître`, `l’artilleur`, `la femme`, `le vieux capitaine`)
/// without any hardcoded title dictionary.
pub fn extract_fr_nominal_subject(tail_words: &[&str]) -> Option<(String, GenderHint)> {
    let first_raw = tail_words
        .first()?
        .trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '’' && c != '-');
    if first_raw.is_empty() {
        return None;
    }
    let first_low = first_raw.to_lowercase();

    // Case A: Elided article `l'<noun>` (`l’artilleur`, `l'aubergiste`, `l’inquisiteur`)
    if first_low.starts_with("l'") || first_low.starts_with("l’") {
        let sep_len = first_low[1..].chars().next().map_or(1, char::len_utf8);
        let head = first_low[1 + sep_len..].trim_matches(|c: char| !c.is_alphabetic() && c != '-');
        if head.chars().count() < 3 || NON_SPEAKER_NOMINAL_HEADS.contains(&head) {
            return None;
        }
        let mut parts = vec![format!("L’{head}")];
        // Optional short post-nominal adjective (`l'homme âgé` -> `L’homme âgé`)
        if let Some(next_raw) = tail_words.get(1) {
            let next = next_raw
                .trim_matches(|c: char| !c.is_alphabetic() && c != '-')
                .to_lowercase();
            if is_valid_nominal_modifier(&next) {
                parts.push(next);
            }
        }
        return Some((parts.join(" "), GenderHint::Unknown));
    }

    // Case B: Definite / demonstrative determiner + 1..=2 noun/adj words, plus possessive
    // `son`/`sa` strictly restricted to explicit human relational roles (`aboya son maître`,
    // `murmura sa mère`) so direct objects like `reprit sa marche` stay excluded.
    const POSSESSIVE_HUMAN_ROLES: &[&str] = &[
        "maître",
        "maîtresse",
        "père",
        "mère",
        "frère",
        "sœur",
        "fils",
        "fille",
        "femme",
        "mari",
        "épouse",
        "époux",
        "compagnon",
        "compagne",
        "ami",
        "amie",
        "chef",
        "capitaine",
        "lieutenant",
        "sergent",
        "colonel",
        "général",
        "commandant",
        "apprenti",
        "apprentie",
        "élève",
        "guide",
        "voisin",
        "voisine",
        "serviteur",
        "servante",
        "garde",
        "supérieur",
        "mentor",
        "roi",
        "reine",
        "prince",
        "princesse",
        "seigneur",
        "dame",
        "oncle",
        "tante",
        "cousin",
        "cousine",
        "neveu",
        "nièce",
        "aîné",
        "cadet",
    ];
    let (det_display, gender, require_human_role) = match first_low.as_str() {
        "le" | "un" | "ce" | "cet" | "mon" => ("Le", GenderHint::Male, false),
        "la" | "une" | "cette" | "ma" => ("La", GenderHint::Female, false),
        "son" => ("Le", GenderHint::Male, true),
        "sa" => ("La", GenderHint::Female, true),
        _ => return None,
    };

    let mut content: Vec<String> = Vec::new();
    for raw in tail_words.iter().skip(1).take(3) {
        let has_trailing_stop = raw.ends_with(['.', ',', ';', ':', '!', '?']);
        let tok = raw
            .trim_matches(|c: char| !c.is_alphabetic() && c != '-')
            .to_lowercase();
        if tok.len() < 2 || is_fr_incise_clause_stopper(&tok) {
            break;
        }
        content.push(tok);
        if has_trailing_stop || content.len() >= 2 {
            break;
        }
    }

    let head = content.last()?.as_str();
    if head.chars().count() < 3 || NON_SPEAKER_NOMINAL_HEADS.contains(&head) {
        return None;
    }
    if require_human_role && !POSSESSIVE_HUMAN_ROLES.contains(&head) {
        return None;
    }
    // Reject if the extracted tokens are solely adverbs/verbs (e.g. `le bien`, `le plus`)
    if matches!(
        head,
        "plus" | "moins" | "bien" | "mal" | "trop" | "très" | "peu" | "même" | "autre" | "autres"
    ) {
        return None;
    }

    Some((format!("{det_display} {}", content.join(" ")), gender))
}

fn is_fr_incise_clause_stopper(tok: &str) -> bool {
    matches!(
        tok,
        "en" | "avec"
            | "sans"
            | "dans"
            | "sur"
            | "sous"
            | "pour"
            | "par"
            | "qui"
            | "que"
            | "qu"
            | "dont"
            | "où"
            | "et"
            | "ou"
            | "mais"
            | "car"
            | "donc"
            | "puis"
            | "alors"
            | "tandis"
            | "comme"
            | "après"
            | "avant"
            | "vers"
            | "chez"
            | "entre"
            | "quand"
            | "lorsque"
            | "contre"
            | "devant"
            | "derrière"
            | "pendant"
            | "selon"
            | "depuis"
            | "hors"
            | "malgré"
            | "au"
            | "aux"
            | "du"
            | "des"
            | "de"
            | "d"
            | "à"
            | "se"
            | "s"
            | "ne"
            | "n"
            | "pas"
            | "tout"
            | "tous"
            | "toute"
            | "toutes"
            | "d'un"
            | "d’un"
            | "d'une"
            | "d’une"
    )
}

fn is_valid_nominal_modifier(tok: &str) -> bool {
    tok.chars().count() >= 3
        && !is_fr_incise_clause_stopper(tok)
        && !NON_SPEAKER_NOMINAL_HEADS.contains(&tok)
        && !FR_SPEECH_VERBS.contains(&tok)
}

/// Extract a generic English nominal speaker phrase right after a speech verb
/// (`said the foreman`, `barked the old captain`).
pub fn extract_en_nominal_subject(tail_words: &[&str]) -> Option<String> {
    let first_low = tail_words
        .first()?
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_ascii_lowercase();
    // Only match unambiguous English determiners (`the`/`an`/`this`/`that`) — omit bare `a`
    // because in French prose `a` is the 3rd-person auxiliary verb *avoir* (`Aldric a monté`).
    if !matches!(first_low.as_str(), "the" | "an" | "this" | "that") {
        return None;
    }
    let mut content: Vec<String> = Vec::new();
    for raw in tail_words.iter().skip(1).take(2) {
        let has_stop = raw.ends_with(['.', ',', ';', ':', '!', '?']);
        let tok = raw
            .trim_matches(|c: char| !c.is_alphabetic() && c != '-')
            .to_ascii_lowercase();
        if tok.len() < 3
            || matches!(
                tok.as_str(),
                "in" | "on"
                    | "at"
                    | "with"
                    | "without"
                    | "as"
                    | "while"
                    | "who"
                    | "that"
                    | "from"
                    | "to"
                    | "by"
                    | "of"
                    | "and"
                    | "or"
                    | "but"
                    | "for"
            )
        {
            break;
        }
        content.push(tok);
        if has_stop {
            break;
        }
    }
    let head = content.last()?.as_str();
    if NON_SPEAKER_NOMINAL_HEADS.contains(&head) {
        return None;
    }
    Some(format!("The {}", content.join(" ")))
}

/// Scan any chapter text (FR or EN) for grammar-grounded nominal speakers appearing strictly in
/// real dialogue speech incises (`— Avancez ! aboie le commandant.`, `“Wait,” said the foreman.`),
/// ignoring ordinary narration verbs (`firent la navette`, `fit un signe`, `fit la moue`, `dit la vérité`).
pub fn extract_incise_nominal_speakers(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let is_nominal = |name: &str| {
        let low = name.to_lowercase();
        low.starts_with("le ")
            || low.starts_with("la ")
            || low.starts_with("l'")
            || low.starts_with("l’")
            || low.starts_with("the ")
    };
    for raw_line in text.lines() {
        let line = strip_italic_tags(raw_line);
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let has_dialogue_cue = starts_with_dialogue_dash(t)
            || t.contains('«')
            || t.contains('»')
            || t.contains('“')
            || t.contains('"');
        if !has_dialogue_cue {
            continue;
        }
        // Scan all French incise boundaries inside the dialogue line (`!`, `?`, `,`, `…`, `»`)
        let body = strip_leading_dialogue_marker(t);
        for (idx, ch) in body.char_indices() {
            if !matches!(ch, '!' | '?' | ',' | '…' | '»') {
                continue;
            }
            let rest = body[idx + ch.len_utf8()..]
                .trim_start_matches(|c: char| c.is_whitespace() || c == '»');
            if let Some((_, info)) = match_fr_incise_prefix(rest) {
                if let Some(ref name) = info.explicit_name {
                    if is_nominal(name) {
                        found.push(name.clone());
                    }
                }
            }
        }
        // Also support English quoted dialogue lines (`“Hold on,” said the foreman.`)
        if t.contains('“') || t.contains('"') {
            if let Some(en_info) = extract_en_incise(t) {
                if let Some(ref name) = en_info.explicit_name {
                    if is_nominal(name) {
                        found.push(name.clone());
                    }
                }
            }
        }
    }
    found
}

fn extract_fr_incise(s: &str) -> Option<InciseInfo> {
    for (idx, ch) in s.char_indices() {
        if matches!(ch, '!' | '?' | ',') {
            let rest = s[idx + ch.len_utf8()..].trim_start();
            if let Some((_, info)) = match_fr_incise_prefix(rest) {
                return Some(info);
            }
        }
    }
    None
}

/// Extract speaker info from the aligned English sentence (e.g. `said Ogilvy`, `he called`,
/// `said Henderson`, `GOOD HEAVENS SAID OGILVY`).
pub fn extract_en_incise(en_text: &str) -> Option<InciseInfo> {
    // Strip quoted portions when standard quotes are present so we only scan the attribution frame!
    let outside = strip_quoted_spans(en_text);
    let scan = if outside.split_whitespace().count() >= 2 {
        outside
    } else {
        en_text.to_string()
    };

    let tokens: Vec<&str> = scan.split_whitespace().collect();
    for (i, tok) in tokens.iter().enumerate() {
        let lower = tok
            .trim_matches(|c: char| !c.is_alphabetic())
            .to_ascii_lowercase();
        let is_speech = EN_SPEECH_VERBS.contains(&lower.as_str());
        let is_thought = EN_THOUGHT_VERBS.contains(&lower.as_str());
        if !is_speech && !is_thought {
            continue;
        }

        // Check `Name verb` (`he called`, `Ogilvy said`), `Name was/is V-ing` (`Marcus was yelling`),
        // or `verb Name` (`said Ogilvy`, `said Henderson`)
        let prev = i.checked_sub(1).and_then(|p| tokens.get(p)).copied();
        let prev2 = prev.and_then(|p| {
            let pl = p
                .trim_matches(|c: char| !c.is_alphabetic())
                .to_ascii_lowercase();
            if matches!(pl.as_str(), "was" | "were" | "is" | "are" | "had") {
                i.checked_sub(2).and_then(|pp| tokens.get(pp)).copied()
            } else {
                None
            }
        });
        let next = tokens.get(i + 1).copied();

        let mut explicit_name = None;
        let mut pronoun_gender = GenderHint::Unknown;
        let mut is_first_person = false;

        for cand in [next, prev2, prev].into_iter().flatten() {
            let clean = cand.trim_matches(|c: char| !c.is_alphabetic());
            let cl = clean.to_ascii_lowercase();
            match cl.as_str() {
                "i" => {
                    is_first_person = true;
                }
                "he" => {
                    if pronoun_gender == GenderHint::Unknown {
                        pronoun_gender = GenderHint::Male;
                    }
                }
                "she" => {
                    if pronoun_gender == GenderHint::Unknown {
                        pronoun_gender = GenderHint::Female;
                    }
                }
                "we" | "they" | "it" | "there" | "that" | "what" | "good" | "well" => {}
                _ => {
                    if explicit_name.is_none()
                        && clean.chars().count() >= 3
                        && clean.chars().next().is_some_and(char::is_uppercase)
                    {
                        // Handle ALL-CAPS aligned words (`SAID OGILVY`) by title-casing
                        let formatted = if clean.chars().all(char::is_uppercase) {
                            let mut chs = clean.chars();
                            match chs.next() {
                                Some(first) => {
                                    format!("{}{}", first, chs.as_str().to_ascii_lowercase())
                                }
                                None => String::new(),
                            }
                        } else {
                            clean.to_string()
                        };
                        explicit_name = Some(formatted);
                    }
                }
            }
        }

        if explicit_name.is_none() && !is_first_person {
            if let Some(role) = extract_en_nominal_subject(&tokens[i + 1..]) {
                explicit_name = Some(role);
            }
        }

        if is_first_person || explicit_name.is_some() || pronoun_gender != GenderHint::Unknown {
            return Some(InciseInfo {
                verb: lower,
                is_thought,
                explicit_name: if is_first_person { None } else { explicit_name },
                pronoun_gender,
                is_first_person,
            });
        }
    }
    None
}

fn strip_quoted_spans(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_quote = false;
    for ch in s.chars() {
        match ch {
            '“' => in_quote = true,
            '”' => {
                in_quote = false;
                out.push(' ');
            }
            '"' => {
                in_quote = !in_quote;
                out.push(' ');
            }
            _ if !in_quote => out.push(ch),
            _ => {}
        }
    }
    out
}

/// Detect a vocative addressee inside a dialogue utterance:
/// - Single-word exclamation (`"Henderson!"`, `"Ogilvy,"`)
/// - Trailing vocative after a comma (`"Si ça te chante, tu peux aller voir, Valen."`)
/// - Leading vocative before a comma (`"Valen, viens voir ceci."`)
fn detect_vocative_addressee(utterance: &str) -> Option<String> {
    const NON_VOCATIVE_STARTERS: &[&str] = &[
        "finalement",
        "mais",
        "alors",
        "non",
        "oui",
        "peut-être",
        "sans",
        "quand",
        "comme",
        "pourtant",
        "cependant",
        "certes",
        "tiens",
        "bon",
        "bien",
        "hélas",
        "allons",
        "voyons",
        "écoute",
        "attends",
        "voici",
        "voilà",
        "well",
        "yes",
        "no",
        "now",
        "then",
        "wait",
        "listen",
        "look",
        "still",
        "perhaps",
        "maybe",
        "however",
        "yet",
    ];
    let trimmed = utterance.trim();
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    // 1. Single-word vocative (`"Henderson!"`)
    if words.len() == 1 {
        let clean = words[0].trim_matches(|c: char| !c.is_alphabetic());
        let low = clean.to_lowercase();
        if clean.chars().count() >= 3
            && clean.chars().next().is_some_and(char::is_uppercase)
            && !NON_VOCATIVE_STARTERS.contains(&low.as_str())
        {
            return Some(clean.to_string());
        }
        return None;
    }
    // 2. Trailing vocative after comma (`"Tu peux aller voir, Valen."`)
    if let Some(comma_pos) = trimmed.rfind(',') {
        let after_comma = trimmed[comma_pos + 1..].trim();
        let after_words: Vec<&str> = after_comma.split_whitespace().collect();
        if after_words.len() == 1 {
            let clean = after_words[0].trim_matches(|c: char| !c.is_alphabetic() && c != '-');
            let low = clean.to_lowercase();
            if clean.chars().count() >= 3
                && clean.chars().next().is_some_and(char::is_uppercase)
                && !NON_VOCATIVE_STARTERS.contains(&low.as_str())
            {
                return Some(clean.to_string());
            }
        }
    }
    // 3. Leading vocative before comma (`"Valen, viens ici."`)
    if words[0].ends_with(',') || words[0].ends_with('!') {
        let clean = words[0].trim_matches(|c: char| !c.is_alphabetic() && c != '-');
        let low = clean.to_lowercase();
        if clean.chars().count() >= 3
            && clean.chars().next().is_some_and(char::is_uppercase)
            && !NON_VOCATIVE_STARTERS.contains(&low.as_str())
        {
            return Some(clean.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_french_dialogue_with_inline_incise_and_vocative() {
        let atoms = parse_unit_atoms(
            "--Henderson! cria-t-il, avez-vous vu le météore, cette nuit?",
            "“Henderson,” he called, “you saw that shooting star last night?”",
            false,
        );
        assert_eq!(atoms.len(), 3, "got: {atoms:?}");
        assert_eq!(atoms[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(atoms[0].fr_text, "Henderson!");
        assert_eq!(atoms[0].vocative_addressee.as_deref(), Some("Henderson"));
        assert_eq!(atoms[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(atoms[1].fr_text, "cria-t-il,");
        assert_eq!(
            atoms[1].incise.as_ref().unwrap().pronoun_gender,
            GenderHint::Male
        );
        assert_eq!(atoms[2].segment_kind, SegmentKind::Dialogue);
        assert_eq!(atoms[2].fr_text, "avez-vous vu le météore, cette nuit?");
    }

    #[test]
    fn splits_french_dialogue_plus_incise_plus_trailing_narration() {
        let atoms = parse_unit_atoms(
            "--Comment? fit-il.--Il est sourd d’une oreille.",
            "“What’s that?” he said. He was deaf in one ear.",
            false,
        );
        assert_eq!(atoms.len(), 3, "got: {atoms:?}");
        assert_eq!(atoms[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(atoms[0].fr_text, "Comment?");
        assert_eq!(atoms[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(atoms[1].fr_text, "fit-il.");
        assert_eq!(atoms[2].segment_kind, SegmentKind::Narration);
        assert_eq!(atoms[2].fr_text, "Il est sourd d’une oreille.");
    }

    #[test]
    fn keeps_parenthetical_dashes_and_scare_quotes_as_narration() {
        let a1 = parse_unit_atoms(
            "Le cylindre était artificiel--creux--avec un sommet qui se dévissait!",
            "The cylinder was artificial—hollow—with an end that screwed out!",
            false,
        );
        assert_eq!(a1.len(), 1);
        assert_eq!(a1[0].segment_kind, SegmentKind::Narration);

        let a2 = parse_unit_atoms(
            "Vers huit heures, des gamins partirent voir “les hommes morts tombés de Mars”.",
            "By eight o’clock boys started for the common to see the “dead men from Mars.”",
            false,
        );
        assert_eq!(a2.len(), 1);
        assert_eq!(a2[0].segment_kind, SegmentKind::Narration);
    }

    #[test]
    fn detects_epub_italics_as_internal_monologue() {
        let atoms = parse_unit_atoms(
            "<i>Non, impossible, ce cylindre n'a rien d'un météore ordinaire.</i>",
            "No, impossible, this cylinder is no ordinary meteor.",
            false,
        );
        assert_eq!(atoms.len(), 1);
        assert_eq!(atoms[0].segment_kind, SegmentKind::InternalMonologue);
    }

    #[test]
    fn splits_first_person_incises_and_preverb_clitics() {
        let a1 = parse_unit_atoms(
            "--Quelles nouvelles de la lande? demandai-je.",
            "“What news from the common?” said I.",
            false,
        );
        assert_eq!(a1.len(), 2, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[1].segment_kind, SegmentKind::Attribution);
        assert!(a1[1].incise.as_ref().unwrap().is_first_person);

        let a2 = parse_unit_atoms(
            "--Qui sommes-nous? lui répondis-je, toussant pour dégager ma gorge.",
            "“What are we?” I answered, clearing my throat.",
            false,
        );
        assert_eq!(a2.len(), 3, "got: {a2:?}");
        assert_eq!(a2[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a2[1].segment_kind, SegmentKind::Attribution);
        assert!(a2[1].incise.as_ref().unwrap().is_first_person);
        assert_eq!(a2[2].segment_kind, SegmentKind::Narration);

        let a3 = parse_unit_atoms(
            "--Vous ne savez donc rien des hommes de Mars? demandai-je? des créatures tombées de Mars?",
            "“Haven’t you heard of the men from Mars?” said I; “the creatures from Mars?”",
            false,
        );
        assert_eq!(a3.len(), 3, "got: {a3:?}");
        assert_eq!(a3[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a3[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(a3[2].segment_kind, SegmentKind::Dialogue);
    }

    #[test]
    fn separates_post_incise_narration_using_en_quote_oracle() {
        // Ch24 real failure: EN has only 1 quote -> FR tail after incise is Narration!
        let a1 = parse_unit_atoms(
            "--Halte! cria-t-il, quand je fus à dix mètres de lui. Je m’arrêtai.",
            "“Stop!” he cried, when I was within ten yards of him, and I stopped.",
            false,
        );
        assert_eq!(a1.len(), 3, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(a1[2].segment_kind, SegmentKind::Narration);

        // Ch24 real failure: period-terminated incise + narrative continuation
        let a2 = parse_unit_atoms(
            "--D’où venez-vous? demanda-t-il. Je réfléchis un instant, l’examinant avec attention.",
            "“Where do you come from?” he said. I thought, surveying him.",
            false,
        );
        assert_eq!(a2.len(), 3, "got: {a2:?}");
        assert_eq!(a2[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a2[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(a2[2].segment_kind, SegmentKind::Narration);

        // Ch07 real failure: long participial incise ending in period
        let a3 = parse_unit_atoms(
            "--Calme-toi, mon ami, dit ma femme en fronçant les sourcils et en posant sa main sur la mienne.",
            "“Don’t, dear!” said my wife, knitting her brows and putting her hand on mine.",
            false,
        );
        assert_eq!(a3.len(), 2, "got: {a3:?}");
        assert_eq!(a3[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a3[1].segment_kind, SegmentKind::Attribution);

        // Ch21 real edge case: descriptive modifier before resumed speech
        let a4 = parse_unit_atoms(
            "--Il y a trop longtemps que je reste tranquille! hurla-t-il, sur un ton qui dut parvenir jusqu’au cylindre. Maintenant je dois aller porter mon témoignage!",
            "“I have been still too long,” he said, in a tone that must have reached the pit, “and now I must bear my witness.”",
            false,
        );
        assert_eq!(a4.len(), 3, "got: {a4:?}");
        assert_eq!(a4[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a4[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(a4[2].segment_kind, SegmentKind::Dialogue);
        assert_eq!(
            a4[2].fr_text,
            "Maintenant je dois aller porter mon témoignage!"
        );
    }

    #[test]
    fn extracts_generic_nominal_incise_speakers_trailing_vocatives_and_closing_guillemets() {
        let a1 = parse_unit_atoms("— Non, arrêtez tout! aboie le commandant.", "", false);
        assert_eq!(a1.len(), 2);
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(
            a1[1].incise.as_ref().unwrap().explicit_name.as_deref(),
            Some("Le commandant")
        );
        assert_eq!(
            a1[1].incise.as_ref().unwrap().pronoun_gender,
            GenderHint::Male
        );

        let a2 = parse_unit_atoms(
            "— Peut-être pourrions-nous essayer, risque le petit apprenti.",
            "",
            false,
        );
        assert_eq!(
            a2[1].incise.as_ref().unwrap().explicit_name.as_deref(),
            Some("Le petit apprenti")
        );

        let a3 = parse_unit_atoms("« Si ça te chante, tu peux y aller, Valen.", "", false);
        assert_eq!(a3[0].vocative_addressee.as_deref(), Some("Valen"));

        let a4 = parse_unit_atoms("» Le vieux soldat a l’air surpris.", "", true);
        assert_eq!(a4.len(), 1);
        assert_eq!(a4[0].segment_kind, SegmentKind::Narration);

        let a5 = parse_unit_atoms("» remarque Valen.", "", true);
        assert_eq!(a5.len(), 1);
        assert_eq!(a5[0].segment_kind, SegmentKind::Attribution);
        assert_eq!(
            a5[0].incise.as_ref().unwrap().explicit_name.as_deref(),
            Some("Valen")
        );
    }

    #[test]
    fn splits_passe_compose_incise_and_en_progressive_tag() {
        let a1 = parse_unit_atoms(
            "« Hé, toi, espèce d’imbécile ! a braillé Marcus.",
            "“You damned fool!” Marcus was yelling.",
            false,
        );
        assert_eq!(a1.len(), 2, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[0].fr_text, "Hé, toi, espèce d’imbécile !");
        assert_eq!(a1[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(a1[1].fr_text, "a braillé Marcus.");
        assert_eq!(
            a1[1].incise.as_ref().unwrap().explicit_name.as_deref(),
            Some("Marcus")
        );

        let en_inc = extract_en_incise("“You damned fool!” Marcus was yelling.").unwrap();
        assert_eq!(en_inc.explicit_name.as_deref(), Some("Marcus"));
        assert_eq!(en_inc.verb, "yelling");
    }

    #[test]
    fn splits_unquoted_thought_incise_and_mid_sentence_guillemets() {
        let a1 = parse_unit_atoms("Curieux, a-t-il pensé.", "Curious, he thought.", false);
        assert_eq!(a1.len(), 2, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::InternalMonologue);
        assert_eq!(a1[0].fr_text, "Curieux,");
        assert_eq!(a1[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(a1[1].fr_text, "a-t-il pensé.");
        assert!(a1[1].incise.as_ref().unwrap().is_thought);
        assert_eq!(
            a1[1].incise.as_ref().unwrap().pronoun_gender,
            GenderHint::Male
        );

        let a2 = parse_unit_atoms(
            "Comme nous passions, le garde a répété : « Halte là ! »",
            "As we passed, the guard repeated: “Halt there!”",
            false,
        );
        assert_eq!(a2.len(), 2, "got: {a2:?}");
        assert_eq!(a2[0].segment_kind, SegmentKind::Narration);
        assert_eq!(a2[1].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a2[1].fr_text, "Halte là !");
    }

    #[test]
    fn detects_trailing_only_closing_quote_as_dialogue() {
        let a1 = parse_unit_atoms(
            "Il te réserve une surprise. »",
            "There’s a surprise.”",
            false,
        );
        assert_eq!(a1.len(), 1, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[0].fr_text, "Il te réserve une surprise.");
    }

    #[test]
    fn non_reflexive_demande_stays_dialogue_and_ellipsis_and_mid_quote_split() {
        let a1 = parse_unit_atoms(
            "« Qui es-tu ? a demandé Marcus.",
            "“Who are you?” Marcus asked.",
            false,
        );
        assert_eq!(a1.len(), 2, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[1].segment_kind, SegmentKind::Attribution);

        let a2 = parse_unit_atoms(
            "« Tu as trouvé quelque chose ? » a demandé Mara.",
            "“Found anything?” Mara asked.",
            false,
        );
        assert_eq!(a2.len(), 2, "got: {a2:?}");
        assert_eq!(a2[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a2[0].fr_text, "Tu as trouvé quelque chose ?");
        assert_eq!(a2[1].segment_kind, SegmentKind::Attribution);

        let a3 = parse_unit_atoms(
            "« Bonjour… a-t-il marmotté.",
            "“Morning,” he muttered.",
            false,
        );
        assert_eq!(a3.len(), 2, "got: {a3:?}");
        assert_eq!(a3[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a3[1].segment_kind, SegmentKind::Attribution);
    }

    #[test]
    fn splits_new_speech_verbs_nonrefl_etre_nbsp_and_leading_comma_incise() {
        for (fr, expected_name) in [
            ("« Non ! est intervenue Clara.", "Clara"),
            ("« Suffit ! a grondé le sergent.", "Le sergent"),
            ("« Dehors ! a rugi Marcus.", "Marcus"),
            ("« Toi ! a couiné le valet.", "Le valet"),
            ("« Ha ! a-t-il croassé.", ""),
            ("« Ça va, a-t-il haleté.", ""),
            ("« Vite, a hoqueté Nora.", "Nora"),
        ] {
            let atoms = parse_unit_atoms(fr, "", false);
            assert_eq!(atoms.len(), 2, "failed for {fr}: {atoms:?}");
            assert_eq!(atoms[0].segment_kind, SegmentKind::Dialogue);
            assert_eq!(atoms[1].segment_kind, SegmentKind::Attribution);
            if !expected_name.is_empty() {
                assert_eq!(
                    atoms[1].incise.as_ref().unwrap().explicit_name.as_deref(),
                    Some(expected_name),
                    "wrong speaker for {fr}"
                );
            }
        }

        // NBSP / narrow NBSP around French colon and guillemet
        let nbsp = parse_unit_atoms(
            "Il a crié\u{00a0}:\u{202f}«\u{00a0}Qui est là ?\u{00a0}»",
            "He shouted, “Who is there?”",
            false,
        );
        assert_eq!(nbsp.len(), 2, "got: {nbsp:?}");
        assert_eq!(nbsp[0].segment_kind, SegmentKind::Narration);
        assert_eq!(nbsp[1].segment_kind, SegmentKind::Dialogue);

        // Orphaned leading comma before an incise
        let lead = parse_unit_atoms(
            ", a-t-il murmuré avec colère.",
            "he murmured angrily.",
            false,
        );
        assert_eq!(lead.len(), 1, "got: {lead:?}");
        assert_eq!(lead[0].segment_kind, SegmentKind::Attribution);
    }

    #[test]
    fn folds_comma_tailed_fr_only_attribution_modifiers() {
        let mid = parse_unit_atoms(
            "— Non, pardonnez-moi ! couina Luc, les larmes aux yeux. J’ai entendu des pas dans la brume.",
            "",
            false,
        );
        assert_eq!(mid.len(), 3, "got: {mid:?}");
        assert_eq!(mid[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(mid[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(mid[1].fr_text, "couina Luc, les larmes aux yeux.");
        assert_eq!(mid[2].segment_kind, SegmentKind::Dialogue);
        assert_eq!(mid[2].fr_text, "J’ai entendu des pas dans la brume.");

        let end = parse_unit_atoms(
            "— Menacez-moi encore et vous le regretterez, coupa Claire, soudain très calme.",
            "",
            false,
        );
        assert_eq!(end.len(), 2, "got: {end:?}");
        assert_eq!(end[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(end[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(end[1].fr_text, "coupa Claire, soudain très calme.");
    }

    #[test]
    fn handles_inline_epub_italics_parenthetical_actions_relative_modifiers_and_possessive_incises()
    {
        // 1. Embedded italic parenthetical thought inside dialogue -> InternalMonologue, no `<i>` leak
        let a1 = parse_unit_atoms(
            "— Pitié ! <i>(« Pitié », j’en ai ma claque.)</i> Vous devez me croire !",
            "",
            false,
        );
        assert_eq!(a1.len(), 3, "got: {a1:?}");
        assert_eq!(a1[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a1[1].segment_kind, SegmentKind::InternalMonologue);
        assert_eq!(a1[1].fr_text, "« Pitié », j’en ai ma claque.");
        assert_eq!(a1[2].segment_kind, SegmentKind::Dialogue);
        assert!(a1.iter().all(|a| !a.fr_text.contains('<')));

        // 2. Non-italic literary parenthetical stage direction inside dialogue -> Narration
        let a2 = parse_unit_atoms(
            "— Elle n’est pas ici. (Aldric secoua tristement la tête.) Ça, on peut dire que…",
            "",
            false,
        );
        assert_eq!(a2.len(), 3, "got: {a2:?}");
        assert_eq!(a2[0].segment_kind, SegmentKind::Dialogue);
        assert_eq!(a2[1].segment_kind, SegmentKind::Narration);
        assert!(a2[1].is_parenthetical_action);
        assert_eq!(a2[1].fr_text, "Aldric secoua tristement la tête.");
        assert_eq!(a2[2].segment_kind, SegmentKind::Dialogue);

        // 3. `riposta` speech verb + possessive human role (`aboya son maître`) + `dont` relative modifier
        let a3 = parse_unit_atoms(
            "— Occupez-vous de vos défauts, riposta Corvis en reculant. Vous avez de quoi faire !",
            "",
            false,
        );
        assert_eq!(a3.len(), 3, "got: {a3:?}");
        assert_eq!(a3[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(
            a3[1].incise.as_ref().unwrap().explicit_name.as_deref(),
            Some("Corvis")
        );

        let a4 = parse_unit_atoms(
            "— Crois-tu cela sans valeur ? aboya son maître en jetant la pierre.",
            "",
            false,
        );
        assert_eq!(a4.len(), 2, "got: {a4:?}");
        assert_eq!(a4[1].segment_kind, SegmentKind::Attribution);
        assert_eq!(
            a4[1].incise.as_ref().unwrap().explicit_name.as_deref(),
            Some("Le maître")
        );

        let a5 = parse_unit_atoms(
            "— Rien qu’une pierre ? grogna Lyra, dont les yeux fixaient les éclats au sol. Vous m’aviez promis mieux !",
            "",
            false,
        );
        assert_eq!(a5.len(), 3, "got: {a5:?}");
        assert_eq!(a5[1].segment_kind, SegmentKind::Attribution);
        assert!(a5[1].fr_text.contains("dont les yeux"));
        assert_eq!(a5[2].segment_kind, SegmentKind::Dialogue);

        // 4. `extract_incise_nominal_speakers` must ignore ordinary narration (`firent la navette`, `fit la moue`, `fit un signe`)
        let prose = "Ses yeux firent la navette entre les deux portes. Il fit un signe et elle fit la moue.\n\
                     Il dit la vérité en silence.\n\
                     — Halte ! aboie le capitaine.";
        let noms = extract_incise_nominal_speakers(prose);
        assert_eq!(noms, vec!["Le capitaine".to_string()]);
    }

    #[test]
    fn handles_em_before_i_short_italics_unshattered_and_trailing_punct_absorption() {
        // HIGH-10: `<em>` before `<i>`, short italic emphasis must NOT shatter narration,
        // and trailing punctuation `.` after `</i>` must not spawn an empty punctuation-only atom!
        let a_em = parse_unit_atoms(
            "<em>Quelle absurdité sans fin</em>, puis <i>encore une longue pensée interne</i>.",
            "",
            false,
        );
        assert!(
            a_em.iter()
                .any(|a| a.segment_kind == SegmentKind::InternalMonologue
                    && a.fr_text.contains("Quelle absurdité sans fin")),
            "<em> before <i> must be parsed cleanly: {a_em:?}"
        );
        assert!(
            a_em.iter().all(|a| a.fr_text.trim() != "."),
            "trailing period after </i> must be absorbed, not orphaned: {a_em:?}"
        );

        let a_short = parse_unit_atoms(
            "Il dit <i>vraiment</i> la vérité (enfin) sans hésiter.",
            "",
            false,
        );
        assert_eq!(
            a_short.len(),
            1,
            "short inline italic and short paren must not shatter one narration sentence: {a_short:?}"
        );
        assert_eq!(a_short[0].segment_kind, SegmentKind::Narration);
        assert!(a_short[0].fr_text.contains("vraiment"));

        // Regression (rust-perf-reviewer #2): full italic with trailing period / uppercase <EM> / ellipsis
        for raw in [
            "<i>Quelle étrange pensée ici</i>.",
            "<EM>Quelle étrange pensée ici</EM>",
        ] {
            let a = parse_unit_atoms(raw, "", false);
            assert_eq!(
                a.len(),
                1,
                "expected single monologue atom for {raw}: {a:?}"
            );
            assert_eq!(a[0].segment_kind, SegmentKind::InternalMonologue);
        }
        let a_ell = parse_unit_atoms("Il rit. <i>Quelle étrange pensée</i>...", "", false);
        assert_eq!(
            a_ell.len(),
            2,
            "ellipsis after </i> must stay attached: {a_ell:?}"
        );
        assert_eq!(a_ell[1].segment_kind, SegmentKind::InternalMonologue);
        assert!(a_ell[1].fr_text.ends_with("..."));
    }
}
