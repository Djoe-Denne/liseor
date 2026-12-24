// Strict 1:1 TypeScript mirrors of Liseor Rust serde contracts
// (`audiobook-dag::character_sheet`, `schema`, `render`, `review_port`, `studio`).

export type CharacterGender = 'unknown' | 'male' | 'female' | 'neutral_posthuman';

export type AgeBand =
  | 'child'
  | 'young_adult'
  | 'adult'
  | 'middle_aged'
  | 'elderly'
  | 'ageless'
  | 'unknown';

export type TemperamentKind =
  | 'neutral'
  | 'choleric'
  | 'biting_gruff'
  | 'malicious'
  | 'affable'
  | 'phlegmatic'
  | 'stoic'
  | 'jovial'
  | 'austere'
  | 'sly'
  | 'earnest'
  | 'docile';

export type SocialPosture =
  | 'neutral'
  | 'commanding'
  | 'menacing_calm'
  | 'submissive_whiny'
  | 'deferential'
  | 'mocking'
  | 'weary';

export type VocalPlacement = 'chest_deep' | 'neutral' | 'light_soft';

export type VocalGrain =
  | 'clean'
  | 'gravelly'
  | 'dry_clipped'
  | 'soft_breathy'
  | 'impaired_articulation';

export type BaseCadence = 'unhurried' | 'measured' | 'brisk';

export type DictionAttitude =
  | 'academic_precise'
  | 'colloquial_blunt'
  | 'warm_gentle'
  | 'deadpan_ironic'
  | 'sharp_biting'
  | 'measured_neutral';

export type EmotionBucket =
  | 'neutral'
  | 'ominous'
  | 'tense'
  | 'fear'
  | 'anger'
  | 'whisper'
  | 'warm'
  | 'ironic'
  | 'sad'
  | 'cold';

export type Pacing = 'slow' | 'normal' | 'fast' | 'urgent';

export type SegmentKind =
  | 'narration'
  | 'dialogue'
  | 'attribution'
  | 'internal_monologue'
  | 'free_indirect';

export type RhetoricalStance =
  | 'analytical'
  | 'ironic'
  | 'sarcastic'
  | 'nervous'
  | 'hesitant'
  | 'urgent'
  | 'reassuring'
  | 'commanding';

export type ReadingStyle = 'neutral' | 'literary' | 'theatrical' | 'faithful';

export interface PhysicalVocalAnatomy {
  gender: CharacterGender;
  age_band: AgeBand;
  accent_or_sociolect?: string | null;
  physical_speech_traits?: string[];
  evidence_quotes?: string[];
  apply_to_internal_monologue: boolean;
}

export interface CoreTemperament {
  primary: TemperamentKind;
  secondary_traits?: string[];
}

export interface ArcModifier {
  start_chapter: number;
  end_chapter?: number | null;
  temperament_override?: TemperamentKind | null;
  condition: string;
  delivery_shift: string;
}

export interface CharacterSheet {
  character_id: string;
  canonical_name: string;
  aliases?: string[];
  social_role?: string | null;
  social_posture?: SocialPosture;
  anatomy: PhysicalVocalAnatomy;
  temperament: CoreTemperament;
  arc_modifiers?: ArcModifier[];
}

export interface VocalSheet {
  character_id: string;
  placement: VocalPlacement;
  grain: VocalGrain;
  cadence: BaseCadence;
  attitude: DictionAttitude;
  lora_archetype_tag: string;
  acting_cue: string;
  pitch_shift_override_st?: number | null;
  pace_scale_override?: number | null;
  rms_offset_override_db?: number | null;
  anchor_bias?: EmotionBucket | null;
  custom_anchor_wav?: string | null;
  custom_anchor_text?: string | null;
  reviewed_by?: string | null;
}

export interface BookCastBible {
  book_title: string;
  characters: CharacterSheet[];
  vocal_sheets: VocalSheet[];
}

export interface ProjectedWordEmphasis {
  source_word: string;
  fr_word: string;
  fr_word_index: number;
  fr_relative_pos: number;
  source_elongation_ratio: number;
  source_z_duration: number;
  alignment_confidence: number;
  target_vowel_stretch_ms: number;
}

export interface ProsodicSpanSummary {
  start_word: number;
  end_word_exclusive: number;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  pause_before_ms: number;
  pause_after_ms: number;
  rms_db: number;
  z_rms: number;
  f0_median_hz?: number | null;
  f0_p90_semitones?: number;
  art_rate_ratio?: number;
  max_internal_pause_ms?: number;
}

export interface DeliveryDirective {
  segment_kind: SegmentKind;
  emotion: EmotionBucket;
  intensity: number;
  pacing: Pacing;
  free_note?: string | null;
}

export interface DeliveryNode {
  node_id: number;
  paragraph_id: number;
  source_unit_index: number;
  fr_text: string;
  en_text: string;
  segment_kind: SegmentKind;
  speaker_id: string;
  addressee_id?: string | null;
  attribution_source: string;
  attribution_confidence: number;
  speech_verb?: string | null;
  prosody?: ProsodicSpanSummary | null;
  word_emphases?: ProjectedWordEmphasis[];
  directive: DeliveryDirective;
  rhetorical_stance?: RhetoricalStance | null;
  pause_before_ms: number;
  pause_after_ms: number;
  needs_llm_escalation: boolean;
  escalation_reasons?: string[];
}

export interface DagCoverageStats {
  total_nodes: number;
  narration_nodes: number;
  dialogue_nodes: number;
  attribution_nodes: number;
  internal_monologue_nodes: number;
  free_indirect_nodes: number;
  characters_discovered: number;
  dialogue_attributed_without_llm: number;
  dialogue_attribution_pct: number;
  total_resolved_without_llm: number;
  total_resolved_without_llm_pct: number;
  llm_escalation_count: number;
  llm_escalation_pct: number;
}

export interface ChapterDag {
  nodes: DeliveryNode[];
  stats: DagCoverageStats;
}

export interface SingleNarratorBlock {
  block_id: number;
  paragraph_id: number;
  node_ids: number[];
  speaker_roles: string[];
  primary_character_id?: string | null;
  character_vocal_cue?: string | null;
  has_dialogue: boolean;
  has_attribution: boolean;
  text: string;
  emotion: EmotionBucket;
  arousal_level: number;
  intensity: number;
  pacing: Pacing;
  pause_before_ms: number;
  pause_after_ms: number;
  target_rms_db: number;
  en_f0_p90_st: number;
  icl_pace_multiplier: number;
  character_pitch_shift_st: number;
  character_pace_scale: number;
  word_emphases?: ProjectedWordEmphasis[];
}

export interface SessionMeta {
  cast_bible_path?: string | null;
  dag_path?: string | null;
  audio_path?: string | null;
  chapter_index: number;
  style: ReadingStyle;
  has_audio: boolean;
  audio_duration_secs?: number | null;
  audition_available: boolean;
  audition_loaded: boolean;
  audition_backend?: string | null;
}

export interface AuditionRequest {
  node_id?: number;
  block_id?: number;
  character_id?: string;
  text?: string;
  emotion?: EmotionBucket;
  pacing?: Pacing;
  intensity?: number;
  style?: ReadingStyle;
  seed?: number;
  character_override?: CharacterSheet;
  vocal_override?: VocalSheet;
  word_emphases?: ProjectedWordEmphasis[];
}

export interface AuditionResult {
  blobUrl: string;
  durationSecs: number;
  wallMs: number;
  rtf: number;
  attempts: number;
  pitchSt: number;
  pace: number;
  emotion: string;
  targetRmsDb: number;
  speakerId: string;
  usedCustomAnchor: boolean;
}

export interface SessionSnapshot {
  meta: SessionMeta;
  cast_bible: BookCastBible | null;
  dag: ChapterDag | null;
  blocks_preview: SingleNarratorBlock[];
}

export interface NodeReviewPatch {
  node_id: number;
  speaker_id?: string;
  addressee_id?: string | null;
  segment_kind?: SegmentKind;
  emotion?: EmotionBucket;
  intensity?: number;
  pacing?: Pacing;
  rhetorical_stance?: RhetoricalStance | null;
  pause_before_ms?: number;
  pause_after_ms?: number;
  fr_text?: string;
  word_emphases?: ProjectedWordEmphasis[];
}

export interface MergeSummary {
  target_id: string;
  merged_source_ids: string[];
  aliases_added: number;
  dag_nodes_rewritten: number;
}

export const EMOTION_OPTIONS: EmotionBucket[] = [
  'neutral',
  'ominous',
  'tense',
  'fear',
  'anger',
  'whisper',
  'warm',
  'ironic',
  'sad',
  'cold',
];

export const SOCIAL_POSTURE_OPTIONS: { value: SocialPosture; label: string }[] = [
  { value: 'neutral', label: 'Neutral' },
  { value: 'commanding', label: 'Commanding (authoritative)' },
  { value: 'menacing_calm', label: 'Menacing Calm (warrior)' },
  { value: 'submissive_whiny', label: 'Submissive / Whiny' },
  { value: 'deferential', label: 'Deferential / Cautious' },
  { value: 'mocking', label: 'Mocking / Taunting' },
  { value: 'weary', label: 'Weary / Resigned' },
];

export const TEMPERAMENT_OPTIONS: TemperamentKind[] = [
  'neutral',
  'choleric',
  'biting_gruff',
  'malicious',
  'affable',
  'phlegmatic',
  'stoic',
  'jovial',
  'austere',
  'sly',
  'earnest',
  'docile',
];

export const STANCE_OPTIONS: RhetoricalStance[] = [
  'analytical',
  'ironic',
  'sarcastic',
  'nervous',
  'hesitant',
  'urgent',
  'reassuring',
  'commanding',
];

export const SEGMENT_KIND_OPTIONS: SegmentKind[] = [
  'narration',
  'dialogue',
  'attribution',
  'internal_monologue',
  'free_indirect',
];

export const PACING_OPTIONS: Pacing[] = ['slow', 'normal', 'fast', 'urgent'];
