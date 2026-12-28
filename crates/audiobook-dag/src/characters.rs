//! Deterministic character entity registry, alias normalization, and coreference state
//! tracking for zero-LLM speaker attribution.

use std::collections::{BTreeMap, HashMap};

use crate::schema::{CharacterEntity, GenderHint};

pub const NARRATOR_ID: &str = "narrator";
pub const PROTAGONIST_ID: &str = "protagonist";

/// Honorifics preceding character names in EN/FR prose.
const MALE_TITLES: &[&str] = &[
    "mr", "m", "monsieur", "lord", "sir", "dr", "docteur", "capt", "colonel", "prof",
];
const FEMALE_TITLES: &[&str] = &[
    "mrs",
    "ms",
    "miss",
    "mme",
    "madame",
    "mlle",
    "mademoiselle",
    "lady",
];

/// Capitalized words that are NOT character names (sentence starters, places, days, months,
/// common literary nouns, pronouns).
const STOP_CAPITALS: &[&str] = &[
    // EN function / sentence starters / pronouns
    "the",
    "a",
    "an",
    "and",
    "but",
    "or",
    "for",
    "nor",
    "so",
    "yet",
    "then",
    "there",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "he",
    "him",
    "his",
    "she",
    "her",
    "they",
    "them",
    "their",
    "we",
    "us",
    "our",
    "you",
    "your",
    "i",
    "my",
    "me",
    "who",
    "what",
    "which",
    "when",
    "where",
    "why",
    "how",
    "if",
    "as",
    "at",
    "by",
    "in",
    "on",
    "of",
    "to",
    "from",
    "with",
    "into",
    "upon",
    "after",
    "before",
    "during",
    "until",
    "while",
    "some",
    "many",
    "most",
    "all",
    "no",
    "not",
    "none",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hundreds",
    "once",
    "soon",
    "still",
    "just",
    "now",
    "here",
    "well",
    "good",
    "lord",
    "god",
    "heavens",
    "ciel",
    "diable",
    "non",
    "oui",
    "eh",
    "bien",
    "mais",
    "puis",
    "alors",
    "enfin",
    "cependant",
    "toutefois",
    "pourtant",
    "néanmoins",
    "certes",
    "sinon",
    "malgré",
    "qui",
    "que",
    "quoi",
    "dont",
    "où",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "lequel",
    "laquelle",
    "lesquels",
    "lesquelles",
    "ceci",
    "celui",
    "celle",
    "ceux",
    "celles",
    "chacun",
    "chacune",
    "aucun",
    "aucune",
    "autre",
    "autres",
    "toute",
    "toutes",
    "jamais",
    "toujours",
    "encore",
    "peut",
    "faut",
    "vers",
    "dans",
    "sur",
    "sous",
    "par",
    "pour",
    "avec",
    "sans",
    "chez",
    "comme",
    "quand",
    "lorsque",
    "après",
    "avant",
    "pendant",
    "depuis",
    "il",
    "ils",
    "elle",
    "elles",
    "je",
    "tu",
    "nous",
    "vous",
    "on",
    "ce",
    "cet",
    "cette",
    "ces",
    "cela",
    "ça",
    "le",
    "la",
    "les",
    "un",
    "une",
    "des",
    "du",
    "au",
    "aux",
    "son",
    "sa",
    "ses",
    "mon",
    "ma",
    "mes",
    "leur",
    "leurs",
    "personne",
    "quelque",
    "quelques",
    "plus",
    "rien",
    "tout",
    "tous",
    "bonne",
    "affaire",
    "comment",
    "très",
    "fort",
    "peu",
    "déjà",
    "ici",
    "là",
    "voici",
    "voilà",
    "or",
    // Common capitalized nouns / cosmology / titles alone / media
    "mars",
    "earth",
    "terre",
    "sun",
    "soleil",
    "moon",
    "lune",
    "thing",
    "chose",
    "common",
    "lande",
    "bridge",
    "pont",
    "street",
    "rue",
    "road",
    "route",
    "station",
    "chronicle",
    "daily",
    "french",
    "english",
    "london",
    "londres",
    "winchester",
    "woking",
    "horsell",
    "ottershaw",
    "berkshire",
    "surrey",
    "middlesex",
    "chobham",
    "addlestone",
    "weybridge",
    "byfleet",
    "maybury",
    "shepperton",
    "walton",
    "sunday",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "fallen",
    "meteorite",
    "trying",
    "early",
    "poor",
    "pauvre",
    "east",
    "west",
    "north",
    "south",
    "est",
    "ouest",
    "nord",
    "sud",
];

/// Fold French diacritics into clean ASCII snake_case slugs so `contremaître` becomes
/// `contremaitre` and `gnôme` becomes `gnome` rather than producing broken `_` gaps (`gn_me`).
pub fn fold_diacritics_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_us = false;
    for ch in raw.trim().to_lowercase().chars() {
        let mapped: Option<&str> = match ch {
            'à' | 'á' | 'â' | 'ä' => Some("a"),
            'ç' => Some("c"),
            'è' | 'é' | 'ê' | 'ë' => Some("e"),
            'ì' | 'í' | 'î' | 'ï' => Some("i"),
            'ò' | 'ó' | 'ô' | 'ö' => Some("o"),
            'ù' | 'ú' | 'û' | 'ü' => Some("u"),
            'œ' => Some("oe"),
            'æ' => Some("ae"),
            c if c.is_ascii_alphanumeric() => {
                out.push(c);
                prev_us = false;
                continue;
            }
            _ => None,
        };
        if let Some(s) = mapped {
            out.push_str(s);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    out.trim_matches('_').to_string()
}

/// Dynamic character ledger tracking confirmed speakers, mentions, gender hints, and recency.
pub struct CharacterRegistry {
    entities: Vec<CharacterEntity>,
    alias_to_idx: HashMap<String, usize>,
    /// Most-recently-mentioned non-narrator character IDs (MRU at back).
    recent_active: Vec<String>,
    /// Last confirmed character who acted as subject or explicit speaker `(id, node_id)`.
    pub last_narrative_subject: Option<(String, usize)>,
    /// Active 2-person dialogue exchange `(last_speaker, previous_speaker)`.
    pub exchange_pair: [Option<String>; 2],
}

impl Default for CharacterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl CharacterRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            entities: Vec::new(),
            alias_to_idx: HashMap::new(),
            recent_active: Vec::new(),
            last_narrative_subject: None,
            exchange_pair: [None, None],
        };
        reg.entities.push(CharacterEntity {
            id: NARRATOR_ID.to_string(),
            canonical_name: "Narrator".to_string(),
            aliases: vec!["narrator".to_string()],
            gender_hint: GenderHint::Unknown,
            mention_count: 0,
            dialogue_node_count: 0,
            first_seen_node: 0,
            last_seen_node: 0,
            audio_cluster_votes: BTreeMap::new(),
            voice_design_hint: None,
        });
        reg.alias_to_idx.insert(NARRATOR_ID.to_string(), 0);
        reg
    }

    /// Normalize a raw mention (`"Mr. Ogilvy"`, `"Ogilvy,"`, `"Le thane"`, `"Le petit contremaître"`)
    /// to `(slug_id, display_name, gender)`.
    pub fn normalize_mention(raw: &str) -> Option<(String, String, GenderHint)> {
        let cleaned = raw
            .trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '’' && c != '-')
            .trim();
        if cleaned.is_empty() {
            return None;
        }

        // Preserve grammar-extracted nominal speaking roles (`Le thane`, `La femme`,
        // `Le petit contremaître`, `L’artilleur`, `The foreman`) as first-class role entities!
        let low_full = cleaned.to_lowercase();
        let is_nominal_role = (low_full.starts_with("le ")
            || low_full.starts_with("la ")
            || low_full.starts_with("l'")
            || low_full.starts_with("l’")
            || low_full.starts_with("the "))
            && cleaned.chars().count() >= 5;
        if is_nominal_role {
            let gender = if low_full.starts_with("le ") {
                GenderHint::Male
            } else if low_full.starts_with("la ") {
                GenderHint::Female
            } else {
                GenderHint::Unknown
            };
            let slug = fold_diacritics_slug(cleaned);
            if slug.len() >= 3 {
                return Some((slug, cleaned.to_string(), gender));
            }
            return None;
        }

        let mut gender = GenderHint::Unknown;
        let mut kept_parts: Vec<&str> = Vec::new();
        for tok in cleaned.split_whitespace() {
            let t =
                tok.trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’');
            if t.is_empty() {
                continue;
            }
            let lower = t.to_ascii_lowercase();
            if MALE_TITLES.contains(&lower.as_str()) {
                gender = GenderHint::Male;
                continue;
            }
            if FEMALE_TITLES.contains(&lower.as_str()) {
                gender = GenderHint::Female;
                continue;
            }
            if matches!(
                lower.as_str(),
                "poor" | "pauvre" | "old" | "vieux" | "young" | "jeune"
            ) {
                continue;
            }
            kept_parts.push(t);
        }

        if kept_parts.is_empty() {
            return None;
        }

        // Reject stopwords and pure lowercase words
        if kept_parts.len() == 1 {
            let lower = kept_parts[0].to_ascii_lowercase();
            if STOP_CAPITALS.contains(&lower.as_str()) || lower.chars().count() < 3 {
                return None;
            }
            if !kept_parts[0].chars().next().is_some_and(char::is_uppercase) {
                return None;
            }
        }

        let display = kept_parts.join(" ");
        let slug = fold_diacritics_slug(&display);

        if slug.len() < 2 || STOP_CAPITALS.contains(&slug.as_str()) {
            return None;
        }
        Some((slug, display, gender))
    }

    /// Register or update a character entity and record its occurrence at `node_id`.
    pub fn record_mention(
        &mut self,
        raw_name: &str,
        node_id: usize,
        gender_override: GenderHint,
        is_dialogue_speaker: bool,
        is_narrative_subject: bool,
    ) -> Option<String> {
        let (slug, display, inferred_gender) = Self::normalize_mention(raw_name)?;
        let gender = if gender_override != GenderHint::Unknown {
            gender_override
        } else {
            inferred_gender
        };

        let idx = if let Some(&existing) = self.alias_to_idx.get(&slug) {
            existing
        } else {
            let new_idx = self.entities.len();
            self.entities.push(CharacterEntity {
                id: slug.clone(),
                canonical_name: display.clone(),
                aliases: vec![display.clone()],
                gender_hint: gender,
                mention_count: 0,
                dialogue_node_count: 0,
                first_seen_node: node_id,
                last_seen_node: node_id,
                audio_cluster_votes: BTreeMap::new(),
                voice_design_hint: None,
            });
            self.alias_to_idx.insert(slug.clone(), new_idx);
            new_idx
        };

        let ent = &mut self.entities[idx];
        ent.mention_count += 1;
        ent.last_seen_node = node_id;
        if is_dialogue_speaker {
            ent.dialogue_node_count += 1;
        }
        if ent.gender_hint == GenderHint::Unknown && gender != GenderHint::Unknown {
            ent.gender_hint = gender;
        }
        if !ent.aliases.iter().any(|a| a.eq_ignore_ascii_case(&display)) {
            ent.aliases.push(display);
        }

        let id = ent.id.clone();
        self.touch_recent(&id);
        if is_narrative_subject || is_dialogue_speaker {
            self.last_narrative_subject = Some((id.clone(), node_id));
        }
        if is_dialogue_speaker {
            self.push_exchange_speaker(&id);
        }
        Some(id)
    }

    /// Record a narrator node without adding narrator to character recency/exchange stacks.
    pub fn record_narrator(&mut self, node_id: usize) {
        if let Some(narr) = self.entities.first_mut() {
            narr.mention_count += 1;
            narr.last_seen_node = node_id;
        }
    }

    /// Record a 1st-person protagonist dialogue turn (`dis-je`, `demandai-je`, `I said`),
    /// creating the `protagonist` character entity lazily and updating recency + exchange pair.
    pub fn record_protagonist_speaker(&mut self, node_id: usize) -> String {
        self.record_protagonist_speaker_with_exchange(node_id, true)
    }

    /// Record the 1st-person protagonist as speaker, optionally updating `exchange_pair`
    /// (`update_exchange = false` for `InternalMonologue` so spoken dialogue alternation stays intact).
    pub fn record_protagonist_speaker_with_exchange(
        &mut self,
        node_id: usize,
        update_exchange: bool,
    ) -> String {
        let idx = if let Some(&existing) = self.alias_to_idx.get(PROTAGONIST_ID) {
            existing
        } else {
            let new_idx = self.entities.len();
            self.entities.push(CharacterEntity {
                id: PROTAGONIST_ID.to_string(),
                canonical_name: "Protagonist (I)".to_string(),
                aliases: vec!["I".to_string(), "je".to_string()],
                gender_hint: GenderHint::Unknown,
                mention_count: 0,
                dialogue_node_count: 0,
                first_seen_node: node_id,
                last_seen_node: node_id,
                audio_cluster_votes: BTreeMap::new(),
                voice_design_hint: None,
            });
            self.alias_to_idx
                .insert(PROTAGONIST_ID.to_string(), new_idx);
            new_idx
        };
        let ent = &mut self.entities[idx];
        ent.mention_count += 1;
        ent.dialogue_node_count += 1;
        ent.last_seen_node = node_id;
        self.touch_recent(PROTAGONIST_ID);
        if update_exchange {
            self.push_exchange_speaker(PROTAGONIST_ID);
        }
        PROTAGONIST_ID.to_string()
    }

    /// Update gender hint on an already-known character ID.
    pub fn update_gender(&mut self, id: &str, gender: GenderHint) {
        if gender == GenderHint::Unknown {
            return;
        }
        if let Some(&idx) = self.alias_to_idx.get(id) {
            if self.entities[idx].gender_hint == GenderHint::Unknown {
                self.entities[idx].gender_hint = gender;
            }
        }
    }

    /// Lookup an already-known character by raw surface form.
    pub fn lookup(&self, raw_name: &str) -> Option<&CharacterEntity> {
        let (slug, _, _) = Self::normalize_mention(raw_name)?;
        self.alias_to_idx.get(&slug).map(|&i| &self.entities[i])
    }

    /// Increment dialogue turn count and update 2-person exchange stack for an attributed speaker.
    pub fn note_dialogue_speaker(&mut self, id: &str, node_id: usize) {
        if let Some(&idx) = self.alias_to_idx.get(id) {
            self.entities[idx].dialogue_node_count += 1;
            self.entities[idx].last_seen_node = node_id;
            self.touch_recent(id);
            self.push_exchange_speaker(id);
        }
    }

    /// Pre-seed known characters, aliases, and gender hints from a whole-book `BookCastBible`
    /// without polluting recency or active-exchange stacks.
    pub fn seed_from_cast_bible(&mut self, bible: &crate::character_sheet::BookCastBible) {
        use crate::character_sheet::CharacterGender;
        for sheet in &bible.characters {
            if sheet.character_id.eq_ignore_ascii_case(NARRATOR_ID) {
                continue;
            }
            let gender = match sheet.anatomy.gender {
                CharacterGender::Male => GenderHint::Male,
                CharacterGender::Female => GenderHint::Female,
                CharacterGender::NeutralPosthuman | CharacterGender::Unknown => GenderHint::Unknown,
            };
            let slug = fold_diacritics_slug(&sheet.canonical_name);
            let id = if slug.len() >= 2 {
                slug
            } else {
                sheet.character_id.clone()
            };
            let idx = if let Some(&existing) = self.alias_to_idx.get(&id) {
                existing
            } else {
                let new_idx = self.entities.len();
                self.entities.push(CharacterEntity {
                    id: id.clone(),
                    canonical_name: sheet.canonical_name.clone(),
                    aliases: vec![sheet.canonical_name.clone()],
                    gender_hint: gender,
                    mention_count: 0,
                    dialogue_node_count: 0,
                    first_seen_node: 0,
                    last_seen_node: 0,
                    audio_cluster_votes: BTreeMap::new(),
                    voice_design_hint: None,
                });
                self.alias_to_idx.insert(id.clone(), new_idx);
                new_idx
            };
            if gender != GenderHint::Unknown {
                self.entities[idx].gender_hint = gender;
            }
            let id_slug = fold_diacritics_slug(&sheet.character_id);
            if id_slug.len() >= 2 {
                self.alias_to_idx.entry(id_slug).or_insert(idx);
            }
            for alias in &sheet.aliases {
                if let Some((a_slug, disp, _)) = Self::normalize_mention(alias) {
                    self.alias_to_idx.entry(a_slug).or_insert(idx);
                    if !self.entities[idx]
                        .aliases
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(&disp))
                    {
                        self.entities[idx].aliases.push(disp);
                    }
                }
            }
        }
    }

    /// Return deduplicated canonical IDs of already-known non-narrator characters mentioned
    /// anywhere in `text` (including genitive/possessive phrases such as `"les lèvres de Valen"`).
    pub fn find_known_characters_in_text(&self, text: &str) -> Vec<String> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let mut found: Vec<String> = Vec::new();
        for (i, raw) in tokens.iter().enumerate() {
            let clean = raw
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’' && c != '-');
            if clean.chars().count() < 2 || !clean.chars().next().is_some_and(char::is_uppercase) {
                continue;
            }
            // Prefer 2-token compound match first (e.g. "Long-Pied", "Jean Valjean")
            if i + 1 < tokens.len() {
                let next = tokens[i + 1].trim_matches(|c: char| {
                    !c.is_alphanumeric() && c != '\'' && c != '’' && c != '-'
                });
                if next.chars().next().is_some_and(char::is_uppercase) {
                    let pair_slug = fold_diacritics_slug(&format!("{clean} {next}"));
                    if let Some(&idx) = self.alias_to_idx.get(&pair_slug) {
                        let id = &self.entities[idx].id;
                        if id != NARRATOR_ID && !found.contains(id) {
                            found.push(id.clone());
                            continue;
                        }
                    }
                }
            }
            let slug = fold_diacritics_slug(clean);
            if let Some(&idx) = self.alias_to_idx.get(&slug) {
                let id = &self.entities[idx].id;
                if id != NARRATOR_ID && !found.contains(id) {
                    found.push(id.clone());
                }
            }
        }
        found
    }

    /// Scan a narrative sentence for mentions of ALREADY-KNOWN characters (e.g. seeded from
    /// `BookCastBible`), recording them into recency without needing a hardcoded action verb list.
    /// The first non-prepositional known character in the sentence becomes `last_narrative_subject`;
    /// object mentions preceded by `de`/`du`/`à`/`au`/`avec`/`pour`/`vers`/`contre` only update
    /// `recent_active` so `"Inès serra l'épaule de Tomas"` keeps `ines` as subject!
    pub fn record_known_mentions_in_text(&mut self, text: &str, node_id: usize) {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let mut set_subject = false;
        for (i, raw) in tokens.iter().enumerate() {
            let clean = raw
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’' && c != '-');
            if clean.chars().count() < 2 || !clean.chars().next().is_some_and(char::is_uppercase) {
                continue;
            }
            let slug = fold_diacritics_slug(clean);
            let Some(&idx) = self.alias_to_idx.get(&slug) else {
                continue;
            };
            let id = self.entities[idx].id.clone();
            if id == NARRATOR_ID {
                continue;
            }
            let prev_lower = if i > 0 {
                tokens[i - 1]
                    .trim_matches(|c: char| !c.is_alphabetic())
                    .to_lowercase()
            } else {
                String::new()
            };
            let is_object_prep = matches!(
                prev_lower.as_str(),
                "de" | "du"
                    | "des"
                    | "d"
                    | "à"
                    | "au"
                    | "aux"
                    | "avec"
                    | "pour"
                    | "vers"
                    | "contre"
                    | "chez"
                    | "par"
                    | "devant"
                    | "derrière"
                    | "of"
                    | "to"
                    | "from"
                    | "with"
                    | "for"
                    | "at"
                    | "by"
            );
            self.entities[idx].mention_count += 1;
            self.entities[idx].last_seen_node = node_id;
            self.touch_recent(&id);
            if !set_subject && !is_object_prep {
                self.last_narrative_subject = Some((id, node_id));
                set_subject = true;
            }
        }
    }

    /// Resolve a pronominal speaker (`he`/`she`/`il`/`elle`) given an optional `excluded_addressee`
    /// (e.g. `"Henderson," he called` excludes `henderson` and resolves `he` -> `ogilvy`!).
    ///
    /// Respects `last_narrative_subject` whenever gender-compatible (rejecting explicit gender
    /// conflicts like `Male` vs `elle`), then scans `recent_active` preferring exact gender matches
    /// before `GenderHint::Unknown` fallbacks.
    pub fn resolve_pronoun_speaker(
        &self,
        gender: GenderHint,
        excluded_addressee: Option<&str>,
        current_node_id: usize,
    ) -> Option<String> {
        // 1. Prefer the last narrative subject if recent (within 20 nodes), compatible, and not the addressee.
        if let Some((ref subj, subj_node)) = self.last_narrative_subject {
            if current_node_id.saturating_sub(subj_node) <= 20
                && excluded_addressee != Some(subj.as_str())
                && self.gender_compatible(subj, gender)
            {
                return Some(subj.clone());
            }
        }
        // 2. Walk recent active characters preferring exact gender match first.
        if gender != GenderHint::Unknown {
            for cid in self.recent_active.iter().rev() {
                if excluded_addressee != Some(cid.as_str()) && self.gender_exact(cid, gender) {
                    return Some(cid.clone());
                }
            }
        }
        // 3. Fallback to any gender-compatible recent active character (`Unknown` allowed).
        for cid in self.recent_active.iter().rev() {
            if excluded_addressee != Some(cid.as_str()) && self.gender_compatible(cid, gender) {
                return Some(cid.clone());
            }
        }
        None
    }

    /// In an unattributed dialogue turn (`--Mais c'est bien plus...`), alternate to the other
    /// participant in the active 2-person exchange (`exchange_pair = [last, previous]`).
    pub fn alternate_exchange_speaker(&self) -> Option<(String, Option<String>)> {
        match (&self.exchange_pair[0], &self.exchange_pair[1]) {
            (Some(last), Some(prev)) if last != prev => Some((prev.clone(), Some(last.clone()))),
            (Some(last), None) => {
                // Fall back to most recent other active character if any
                let other = self
                    .recent_active
                    .iter()
                    .rev()
                    .find(|c| c.as_str() != last.as_str())
                    .cloned();
                other.map(|o| (o, Some(last.clone())))
            }
            _ => None,
        }
    }

    /// Most likely addressee when `speaker_id` speaks in the current scene
    /// (only considers characters active within the last 12 nodes so solo exclamations stay `None`).
    pub fn infer_addressee(&self, speaker_id: &str, current_node_id: usize) -> Option<String> {
        let is_recent = |cid: &str| -> bool {
            self.alias_to_idx
                .get(cid)
                .map(|&i| current_node_id.saturating_sub(self.entities[i].last_seen_node) <= 12)
                .unwrap_or(false)
        };
        if let Some(ref last) = self.exchange_pair[0] {
            if last != speaker_id && is_recent(last) {
                return Some(last.clone());
            }
        }
        if let Some(ref prev) = self.exchange_pair[1] {
            if prev != speaker_id && is_recent(prev) {
                return Some(prev.clone());
            }
        }
        self.recent_active
            .iter()
            .rev()
            .find(|c| c.as_str() != speaker_id && is_recent(c))
            .cloned()
    }

    /// Record an audio voice cluster vote for a character entity.
    pub fn record_cluster_vote(&mut self, character_id: &str, cluster_id: usize) {
        if let Some(&idx) = self.alias_to_idx.get(character_id) {
            *self.entities[idx]
                .audio_cluster_votes
                .entry(cluster_id)
                .or_insert(0) += 1;
        }
    }

    pub fn into_entities(self) -> Vec<CharacterEntity> {
        self.entities
    }

    pub fn entities(&self) -> &[CharacterEntity] {
        &self.entities
    }

    fn gender_exact(&self, id: &str, requested: GenderHint) -> bool {
        if requested == GenderHint::Unknown {
            return false;
        }
        self.alias_to_idx
            .get(id)
            .map(|&i| self.entities[i].gender_hint == requested)
            .unwrap_or(false)
    }

    fn gender_compatible(&self, id: &str, requested: GenderHint) -> bool {
        if requested == GenderHint::Unknown {
            return true;
        }
        match self
            .alias_to_idx
            .get(id)
            .map(|&i| self.entities[i].gender_hint)
        {
            Some(GenderHint::Unknown) | None => true,
            Some(g) => g == requested,
        }
    }

    fn touch_recent(&mut self, id: &str) {
        if id == NARRATOR_ID {
            return;
        }
        self.recent_active.retain(|x| x != id);
        self.recent_active.push(id.to_string());
    }

    fn push_exchange_speaker(&mut self, id: &str) {
        if id == NARRATOR_ID {
            return;
        }
        if self.exchange_pair[0].as_deref() == Some(id) {
            return;
        }
        let prev = self.exchange_pair[0].take();
        self.exchange_pair[1] = prev;
        self.exchange_pair[0] = Some(id.to_string());
    }
}

/// Scan a narrative sentence (EN + FR) for capitalized character names acting as subjects
/// (skipping names immediately preceded by spatial prepositions like `over Winchester`,
/// `in Berkshire`, `vers Woking`, `sur Ottershaw`).
pub fn extract_narrative_character_mentions(
    en_text: &str,
    fr_text: &str,
) -> Vec<(String, GenderHint, bool)> {
    let mut found = Vec::new();
    for text in [en_text, fr_text] {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        for (i, raw) in tokens.iter().enumerate() {
            let clean =
                raw.trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '’' && c != '-');
            if clean.chars().count() < 3 {
                continue;
            }
            if !clean.chars().next().is_some_and(char::is_uppercase) {
                continue;
            }
            // Reject ALL-CAPS tokens (e.g. acronyms or raw CTC tokens) as person names.
            if clean.chars().all(|c| !c.is_lowercase()) {
                continue;
            }
            let lower = clean.to_ascii_lowercase();
            if STOP_CAPITALS.contains(&lower.as_str()) {
                continue;
            }
            // At sentence start (index 0), common inanimate nouns like `Air`, `Time`, `Water`
            // are capitalized solely because of punctuation — skip common non-person starters
            // unless preceded by a person title or followed by a human-only speech/action verb.
            let next_lower = tokens
                .get(i + 1)
                .map(|t| {
                    t.trim_matches(|c: char| !c.is_alphabetic())
                        .to_ascii_lowercase()
                })
                .unwrap_or_default();
            // For multi-word proper names (`Valen dan Corvis observa`, `Aldric Main-de-Fer grogna`),
            // also look at the verb immediately following the compound surname!
            let compound_next_lower = if !raw.ends_with([',', '.', ';', ':', '!', '?']) {
                let look_idx = if matches!(
                    next_lower.as_str(),
                    "dan" | "de" | "du" | "des" | "von" | "van" | "al" | "ben"
                ) && tokens.get(i + 2).is_some_and(|t| {
                    t.trim_matches(|c: char| !c.is_alphabetic() && c != '-')
                        .chars()
                        .next()
                        .is_some_and(char::is_uppercase)
                }) {
                    Some(i + 3)
                } else if tokens.get(i + 1).is_some_and(|t| {
                    let c = t.trim_matches(|ch: char| !ch.is_alphabetic() && ch != '-');
                    c.chars().count() >= 3 && c.chars().next().is_some_and(char::is_uppercase)
                }) {
                    Some(i + 2)
                } else {
                    None
                };
                look_idx
                    .and_then(|j| tokens.get(j))
                    .map(|t| {
                        t.trim_matches(|c: char| !c.is_alphabetic())
                            .to_ascii_lowercase()
                    })
                    .unwrap_or_default()
            } else {
                String::new()
            };
            if i == 0
                && matches!(
                    next_lower.as_str(),
                    "was" | "is" | "were" | "had" | "était" | "fut" | "avait"
                )
                && matches!(
                    lower.as_str(),
                    "air"
                        | "water"
                        | "fire"
                        | "heat"
                        | "light"
                        | "night"
                        | "day"
                        | "time"
                        | "metal"
                        | "sand"
                        | "smoke"
                        | "steam"
                        | "sound"
                        | "silence"
                        | "nothing"
                        | "something"
                        | "everything"
                        | "eau"
                        | "feu"
                        | "nuit"
                        | "jour"
                        | "temps"
                        | "métal"
                        | "sable"
                )
            {
                continue;
            }
            // Skip names preceded by spatial/geographic prepositions (`over Winchester`, `into Woking`, `vers Horsell`)
            let prev_lower = if i > 0 {
                tokens[i - 1]
                    .trim_matches(|c: char| !c.is_alphabetic())
                    .to_ascii_lowercase()
            } else {
                String::new()
            };
            if matches!(
                prev_lower.as_str(),
                "in" | "into"
                    | "at"
                    | "over"
                    | "from"
                    | "between"
                    | "towards"
                    | "across"
                    | "near"
                    | "by"
                    | "on"
                    | "dans"
                    | "vers"
                    | "sur"
                    | "par"
                    | "de"
                    | "du"
                    | "au"
                    | "aux"
                    | "entre"
                    | "près"
                    | "contre"
            ) {
                continue;
            }
            // Generic apposition personhood cue (zero hardcoded title list!):
            // - Forward: `Name, le <role>` / `Name, the <role>`
            // - Backward: `le <role> Name` / `the <role> Name`
            let has_apposition_context = (raw.ends_with(',')
                && matches!(next_lower.as_str(), "le" | "la" | "l" | "the"))
                || (i >= 2
                    && !prev_lower.is_empty()
                    && matches!(
                        tokens[i - 2]
                            .trim_matches(|c: char| !c.is_alphabetic())
                            .to_lowercase()
                            .as_str(),
                        "le" | "la" | "un" | "une" | "the"
                    )
                    && tokens[i - 1].chars().next().is_some_and(char::is_lowercase));

            // Check preceding/following word for a human title, action, speech, or cognition verb
            // (covering English + French past AND present-tense literary narration) to confirm personhood.
            let has_person_context = has_apposition_context
                || matches!(
                    prev_lower.as_str(),
                    "mr" | "mrs"
                        | "ms"
                        | "miss"
                        | "dr"
                        | "lord"
                        | "sir"
                        | "lady"
                        | "monsieur"
                        | "madame"
                        | "mademoiselle"
                        | "seigneur"
                        | "maître"
                        | "dame"
                        | "capitaine"
                        | "lieutenant"
                        | "sergent"
                        | "colonel"
                        | "docteur"
                        | "professeur"
                        | "poor"
                        | "pauvre"
                        | "saw"
                        | "vit"
                        | "voit"
                        | "met"
                        | "rencontra"
                        | "rencontre"
                        | "said"
                        | "cried"
                        | "called"
                        | "asked"
                        | "replied"
                        | "dit"
                        | "fit"
                        | "fait"
                        | "demanda"
                        | "demande"
                        | "répondit"
                        | "répond"
                        | "cria"
                        | "crie"
                        | "s'écria"
                        | "s’écria"
                        | "s'écrie"
                        | "s’écrie"
                        | "remarque"
                        | "remarqua"
                        | "observe"
                        | "observa"
                        | "grogne"
                        | "grogna"
                        | "grommelle"
                        | "grommela"
                        | "aboie"
                        | "aboya"
                        | "murmure"
                        | "murmura"
                        | "chuchote"
                        | "chuchota"
                        | "risque"
                        | "risqua"
                        | "marmonne"
                        | "marmonna"
                        | "marmotte"
                        | "bredouille"
                        | "maugrée"
                        | "opine"
                        | "confirme"
                        | "ajoute"
                        | "ajouta"
                        | "reprend"
                        | "reprit"
                        | "soupire"
                        | "soupira"
                        | "ricane"
                        | "ricana"
                        | "hurle"
                        | "hurla"
                        | "lance"
                        | "lança"
                        | "tranche"
                        | "trancha"
                        | "rétorque"
                        | "rétorqua"
                        | "réplique"
                        | "répliqua"
                        | "riposte"
                        | "riposta"
                        | "tonne"
                        | "tonna"
                        | "persifle"
                        | "persifla"
                        | "susurre"
                        | "susurra"
                        | "chantonne"
                        | "chantonna"
                        | "renchérit"
                        | "hèle"
                        | "héla"
                        | "vocifère"
                        | "vociféra"
                        | "bougonne"
                        | "bougonna"
                        | "ronchonne"
                        | "ronchonna"
                        | "glapit"
                        | "gronde"
                        | "gronda"
                        | "souffle"
                        | "souffla"
                        | "insiste"
                        | "insista"
                        | "objecte"
                        | "objecta"
                        | "proteste"
                        | "protesta"
                        | "bafouille"
                        | "bafouilla"
                        | "balbutie"
                        | "balbutia"
                        | "couine"
                        | "couina"
                        | "halète"
                        | "haleta"
                        | "lâche"
                        | "lâcha"
                        | "coupe"
                        | "coupa"
                        | "braille"
                        | "brailla"
                        | "rugit"
                        | "confie"
                        | "confia"
                        | "assure"
                        | "assura"
                        | "conclut"
                        | "peste"
                        | "pesta"
                        | "crache"
                        | "cracha"
                        | "beugle"
                        | "beugla"
                        | "gueule"
                        | "gueula"
                        | "croasse"
                        | "croassa"
                        | "hoquette"
                        | "hoqueta"
                        | "siffle"
                        | "siffla"
                        | "clame"
                        | "clama"
                        | "intervint"
                )
                || is_person_following_verb(&next_lower)
                || (!compound_next_lower.is_empty()
                    && is_person_following_verb(&compound_next_lower));
            if !has_person_context {
                continue;
            }
            let gender = if matches!(
                prev_lower.as_str(),
                "mr" | "m" | "monsieur" | "lord" | "sir"
            ) {
                GenderHint::Male
            } else if matches!(
                prev_lower.as_str(),
                "mrs" | "ms" | "miss" | "mme" | "mlle" | "lady"
            ) {
                GenderHint::Female
            } else {
                GenderHint::Unknown
            };
            let preceded_by_object_verb = matches!(
                prev_lower.as_str(),
                "saw"
                    | "vit"
                    | "met"
                    | "rencontra"
                    | "found"
                    | "trouva"
                    | "called"
                    | "appela"
                    | "told"
                    | "asked"
                    | "heard"
                    | "watched"
                    | "regarda"
                    | "écouta"
            );
            let is_subject = !preceded_by_object_verb
                && (i <= 2
                    || matches!(
                        next_lower.as_str(),
                        "stood"
                            | "rose"
                            | "went"
                            | "ran"
                            | "was"
                            | "had"
                            | "saw"
                            | "vit"
                            | "se"
                            | "resta"
                            | "dirigea"
                            | "demeura"
                            | "called"
                            | "appela"
                    ));
            found.push((clean.to_string(), gender, is_subject));
        }
    }
    found
}

fn is_person_following_verb(next_lower: &str) -> bool {
    matches!(
        next_lower,
        "said"
            | "cried"
            | "called"
            | "asked"
            | "replied"
            | "whispered"
            | "shouted"
            | "stood"
            | "rose"
            | "went"
            | "ran"
            | "walked"
            | "looked"
            | "saw"
            | "heard"
            | "found"
            | "was"
            | "had"
            | "did"
            | "felt"
            | "thought"
            | "who"
            | "described"
            | "stated"
            | "remained"
            | "tried"
            | "dropped"
            | "snatched"
            | "se"
            | "s'est"
            | "s’est"
            | "est"
            | "a"
            | "fait"
            | "dit"
            | "répond"
            | "demande"
            | "remarque"
            | "remarqua"
            | "observe"
            | "observa"
            | "grogne"
            | "grogna"
            | "grommelle"
            | "grommela"
            | "aboie"
            | "aboya"
            | "murmure"
            | "murmura"
            | "chuchote"
            | "chuchota"
            | "risque"
            | "risqua"
            | "marmonne"
            | "marmonna"
            | "soupire"
            | "soupira"
            | "ricane"
            | "ricana"
            | "hurle"
            | "hurla"
            | "crie"
            | "cria"
            | "reprit"
            | "reprend"
            | "ajouta"
            | "ajoute"
            | "répondit"
            | "demanda"
            | "parla"
            | "parle"
            | "fronça"
            | "fronce"
            | "regarde"
            | "sourit"
            | "hausse"
            | "hoche"
            | "lève"
            | "prend"
            | "pose"
            | "porte"
            | "marche"
            | "court"
            | "monte"
            | "descend"
            | "tourne"
            | "tente"
            | "cherche"
            | "trouve"
            | "sait"
            | "pense"
            | "croit"
            | "veut"
            | "peut"
            | "doit"
            | "reste"
            | "fut"
            | "était"
            | "avait"
            | "resta"
            | "alla"
            | "courut"
            | "regarda"
            | "vit"
            | "décrivit"
            | "établit"
            | "qui"
            | "demeura"
            | "rencontra"
            | "dirigea"
            | "riposta"
            | "tonna"
            | "persifla"
            | "susurra"
            | "chantonna"
            | "renchérit"
            | "héla"
            | "vociféra"
            | "bougonna"
            | "ronchonna"
            | "glapit"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_pronoun_excluding_vocative_addressee() {
        let mut reg = CharacterRegistry::new();
        reg.record_mention("Ogilvy", 10, GenderHint::Male, false, true);
        reg.record_mention("Henderson", 12, GenderHint::Male, false, false);

        // `"Henderson," he called` -> addressee is henderson, so `he` must resolve to ogilvy!
        let speaker = reg.resolve_pronoun_speaker(GenderHint::Male, Some("henderson"), 13);
        assert_eq!(speaker.as_deref(), Some("ogilvy"));
    }

    #[test]
    fn alternates_speakers_in_unattributed_dialogue() {
        let mut reg = CharacterRegistry::new();
        reg.record_mention("Ogilvy", 10, GenderHint::Male, true, false);
        reg.record_mention("Henderson", 11, GenderHint::Male, true, false);

        let (next, addr) = reg.alternate_exchange_speaker().expect("should alternate");
        assert_eq!(next, "ogilvy");
        assert_eq!(addr.as_deref(), Some("henderson"));
    }
}
